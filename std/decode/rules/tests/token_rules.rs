//! The token rules as the engine reads them: widths, ids, links, valid outputs, and refused words.
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::sample::Sample;
use coral_decode_rules::token::sample_one::{vocab_of_words, SampleOne};
use coral_graph_ir::operators;
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_graph_ir::plugin::list::Named;
use coral_runtime_plugin::plugin::step_rule::StepRule;
use coral_runtime_plugin::plugin::{NamedTensor, Request, TensorData};

operators! {
    /// The two ops that the rule asks for.
    type Ops = [Sample, FeedToken];
    struct Held;
}
type Rule = SampleOne<Ops, Held>;

/// across, within, input_edge, input_node, input_stage, first_stage, stage, fed, output, position,
/// settings, load_edge, load_stage, feeds, feed_edge, join.
const LINKS: [u64; 16] = [0, 0, 0, 1, 1, 0, 0, 1, 7, 2, 3, 5, 2, 0, 0, 0];

fn word(w: i32) -> TensorData {
    TensorData {
        codec: TensorCodec::Int(WordKindData::I32),
        shape: vec![1],
        bytes: w.to_le_bytes().to_vec(),
    }
}

#[test]
fn widths_ids_and_links() {
    let mut w1 = LINKS.to_vec();
    w1.push(32000);
    let one = <Rule as DecodeSpec<Ops>>::of_words(&w1).expect("seventeen words");
    assert_eq!(StepRule::<Ops>::width_exec(&one), 1);
    assert_eq!(<Rule as Named>::id_exec(), "coral/sample-one");
    let l = <Rule as DecodeSpec<Ops>>::links_exec(&w1);
    assert_eq!(
        (
            l.output.0,
            l.input_node.0,
            l.leaves.len(),
            l.kept.len(),
            l.input_stage,
            l.first_stage
        ),
        (7, 1, 2, 0, 1, 0)
    );
}

#[test]
fn refused_words_and_valid_outputs() {
    assert!(
        <Rule as DecodeSpec<Ops>>::of_words(&LINKS).is_none(),
        "the vocabulary is missing"
    );
    let mut w = LINKS.to_vec();
    w.push(0);
    assert!(
        <Rule as DecodeSpec<Ops>>::of_words(&w).is_none(),
        "an empty vocabulary"
    );
    // A row of fourteen words, without the three of the feed edge, is refused by name.
    let short = [&LINKS[..13], &[10]].concat();
    assert!(
        <Rule as DecodeSpec<Ops>>::of_words(&short).is_none(),
        "fourteen words"
    );
    let d = sample_deployment(vec![coral_graph_ir::data::OpKindData::Discrete]);
    assert_eq!(
        <Rule as DecodeSpec<Ops>>::check_matches_deployment(&short, &d),
        Err("sample-one takes seventeen words: sixteen link words, then the vocabulary; fourteen more for each kind of value, four kinds at most; and the most steps of a record")
    );
    let mut w1 = LINKS.to_vec();
    w1.push(10);
    let one = <Rule as DecodeSpec<Ops>>::of_words(&w1).expect("seventeen words");
    let valid = |t: &TensorData| StepRule::<Ops>::valid(&one, &t.as_ref());
    assert!(
        valid(&word(0)) && valid(&word(9)),
        "tokens of the vocabulary"
    );
    assert!(
        !valid(&word(-1)) && !valid(&word(10)),
        "no choice, or past the vocabulary"
    );
}

/// A kind of auxiliary input of four rows, of 2 by 3 bytes each, whose placeholder tokens are the
/// integers from 10 on: edge 6, stage 3, leaf 9.
const KIND: [u64; 14] = [6, 3, 9, 1, 0, 3, 4, 2, 3, 0, 1, 10, 4, 1];

/// The words of the rule over ten tokens, with these kinds of auxiliary input.
fn with_kinds(kinds: &[[u64; 14]]) -> Vec<u64> {
    let mut w = LINKS.to_vec();
    w.push(10);
    w.extend(kinds.iter().flatten());
    w
}

#[test]
fn the_words_after_the_vocabulary_name_the_kinds_of_value() {
    let whole = [7, 4, 8, 0, 5, 1, 6, 0, 0, 0, 0, 0, 0, 0];
    let l = <Rule as DecodeSpec<Ops>>::links_exec(&with_kinds(&[KIND, whole]));
    assert_eq!(l.kept, [6, 7]);
    let [picture, adapter] = l.aux_input_kinds.as_slice() else {
        panic!("two kinds")
    };
    assert_eq!(
        (
            picture.name.as_str(),
            picture.edge,
            picture.stage,
            picture.leaf.0
        ),
        ("value-0", 6, 3, 9)
    );
    assert_eq!(picture.shape, [4, 2, 3]);
    assert!(matches!(picture.codec, TensorCodec::Int(WordKindData::U8)));
    assert_eq!(
        picture.places.map(|p| (p.first, p.rows, p.together)),
        Some((10, 4, true))
    );
    assert_eq!(
        (
            adapter.name.as_str(),
            adapter.shape.as_slice(),
            adapter.places.is_none()
        ),
        ("value-1", &[6][..], true)
    );
    assert!(matches!(adapter.codec, TensorCodec::Table(c) if c.0 == 5));
    // No kind: the links of a model of tokens alone.
    let plain = <Rule as DecodeSpec<Ops>>::links_exec(&with_kinds(&[]));
    assert!(plain.kept.is_empty() && plain.aux_input_kinds.is_empty());
    // A kind that is cut short, or a fifth one.
    let words = with_kinds(&[KIND]);
    assert!(<Rule as DecodeSpec<Ops>>::of_words(&words[..30]).is_none());
    assert!(<Rule as DecodeSpec<Ops>>::of_words(&with_kinds(&[KIND; 4])).is_some());
    assert!(<Rule as DecodeSpec<Ops>>::of_words(&with_kinds(&[KIND; 5])).is_none());
}

#[test]
fn a_prompt_may_hold_the_placeholder_tokens_of_a_kind_and_an_output_none() {
    let rule = |kinds: &[[u64; 14]]| {
        <Rule as DecodeSpec<Ops>>::of_words(&with_kinds(kinds)).expect("whole kinds")
    };
    let mut q = request(1, 0);
    q.inputs[0] = named("prompt", &[1, 10, 11, 12, 13, 2]);
    let admits = |r: &Rule, q: &Request| StepRule::<Ops>::admits(r, q);
    assert!(admits(&rule(&[KIND]), &q) && !admits(&rule(&[]), &q));
    q.inputs[0] = named("prompt", &[1, 14, 2]);
    assert!(
        !admits(&rule(&[KIND]), &q),
        "14 is no token and stands for no row"
    );
    assert!(
        !StepRule::<Ops>::valid(&rule(&[KIND]), &word(10).as_ref()),
        "a placeholder token is no output"
    );
    // A placeholder token that is a token of the vocabulary: the rule and the deployment do not
    // fit.
    let d = sample_deployment(vec![coral_graph_ir::data::OpKindData::Discrete]);
    let mut low = KIND;
    low[11] = 9;
    assert_eq!(
        <Rule as DecodeSpec<Ops>>::check_matches_deployment(&with_kinds(&[low]), &d),
        Err("a placeholder token for a row of a value is a token of the vocabulary")
    );
}

/// **A kind whose words describe no kind of auxiliary input is refused**, by the rule and by the
/// frontend's reading of its vocabulary, with each wrong word in turn: such words would otherwise
/// be read as another kind, or ignored.
#[test]
fn a_kind_that_is_badly_written_is_refused() {
    let d = sample_deployment(vec![coral_graph_ir::data::OpKindData::Discrete]);
    let whole: [u64; 14] = [7, 4, 8, 0, 5, 1, 6, 0, 0, 0, 0, 0, 0, 0];
    let badly =
        Err("the words of a kind of value: a number format, a number of dimensions or a flag that there is none of, or a word where the kind has nothing to say");
    let takes = |kind: [u64; 14]| {
        // The kind stands after one that is right.
        let w = with_kinds(&[KIND, kind]);
        let rule = <Rule as DecodeSpec<Ops>>::of_words(&w).is_some();
        assert_eq!(rule, vocab_of_words(&w).is_some());
        assert_eq!(
            rule,
            <Rule as DecodeSpec<Ops>>::check_matches_deployment(&w, &d) != badly
        );
        rule
    };
    assert!(takes(KIND) && takes(whole));
    assert!(
        takes([6, 3, 9, 2, 0, 4, 4, 2, 3, 5, 1, 10, 4, 0]),
        "four dimensions, of words"
    );
    let with = |mut kind: [u64; 14], at: usize, word: u64| {
        kind[at] = word;
        takes(kind)
    };
    for (at, word) in [
        (3, 3),
        (4, 1),
        (5, 0),
        (5, 5),
        (5, u64::MAX),
        (9, 1),
        (10, 2),
        (13, 2),
    ] {
        assert!(!with(KIND, at, word), "word {at} of a picture is {word}");
    }
    for (at, word) in [(7, 1), (8, 1), (9, 1), (11, 1), (12, 1), (13, 1)] {
        assert!(
            !with(whole, at, word),
            "word {at} of a kind for the whole request is {word}"
        );
    }
}

/// **No placeholder tokens where a step takes its token from the device**: `coral/feed-word` turns
/// every integer outside the vocabulary into token 0, so each row of an image would be lost. A kind
/// for the whole request has no placeholder tokens, and is allowed beside it.
#[test]
fn a_kind_with_placeholder_tokens_and_a_token_from_the_device_are_refused_together() {
    let d = sample_deployment(vec![coral_graph_ir::data::OpKindData::Discrete]);
    let whole: [u64; 14] = [7, 4, 8, 0, 5, 1, 6, 0, 0, 0, 0, 0, 0, 0];
    let lost = Err(
        "a step may take its token from the device, where a placeholder token for a row of a value would become token 0",
    );
    let says = |kinds: &[[u64; 14]], feeds: u64| {
        let mut w = with_kinds(kinds);
        w[13] = feeds;
        <Rule as DecodeSpec<Ops>>::check_matches_deployment(&w, &d)
    };
    assert_eq!((says(&[KIND], 1), says(&[whole, KIND], 1)), (lost, lost));
    assert!(says(&[KIND], 0) != lost && says(&[whole], 1) != lost && says(&[], 1) != lost);
}

/// **A model whose requests have images takes draft tokens too**: the most steps of a record follow
/// the kinds, and the prompt's placeholder tokens are admitted as they are without that word.
#[test]
fn draft_tokens_stand_beside_kinds_of_value() {
    for kinds in [&[][..], &[KIND], &[KIND; 4]] {
        let words = [&with_kinds(kinds)[..], &[6]].concat();
        let rule = <Rule as DecodeSpec<Ops>>::of_words(&words).expect("whole kinds and the steps");
        assert_eq!(StepRule::<Ops>::width_exec(&rule), 6);
        let links = <Rule as DecodeSpec<Ops>>::links_exec(&words);
        assert_eq!(links.aux_input_kinds.len(), kinds.len());
        let mut q = request(1, 0);
        q.inputs[0] = named("prompt", &[1, 10, 11, 12, 13, 2]);
        assert_eq!(StepRule::<Ops>::admits(&rule, &q), !kinds.is_empty());
    }
}

fn named(name: &str, w: &[u32]) -> NamedTensor {
    NamedTensor {
        name: name.into(),
        data: TensorData::of_u32s(w),
    }
}

/// A request with a prompt of `rows` rows, `max_new` 10, temperature 1, top-p 0.9 and the min-p
/// word `min_p`.
fn request(rows: usize, min_p: u32) -> Request {
    sampled(rows, 0x3f80_0000, min_p)
}

/// The same with the temperature word `temperature`.
fn sampled(rows: usize, temperature: u32, min_p: u32) -> Request {
    let params = vec![
        named("max_new", &[10]),
        named("sampling", &[temperature, 0, 0x3f66_6666, min_p]),
    ];
    let inputs = if rows == 0 {
        vec![]
    } else {
        vec![named("prompt", &vec![1; rows])]
    };
    Request {
        inputs,
        params,
        rule: RuleIx(0),
    }
}

#[test]
fn admission_and_the_most_steps() {
    let mut w1 = LINKS.to_vec();
    w1.push(10);
    let one = <Rule as DecodeSpec<Ops>>::of_words(&w1).expect("seventeen words");
    let admits = |q: &Request| StepRule::<Ops>::admits(&one, q);
    assert!(
        admits(&request(3, 0)) && admits(&request(3, 0x0080_0000)),
        "min-p off, or the smallest normal"
    );
    assert!(
        !admits(&request(3, 1)) && !admits(&request(3, 0x007f_ffff)),
        "a positive subnormal min-p"
    );
    assert!(
        admits(&sampled(3, 0, 0)) && admits(&sampled(3, 0x0080_0000, 0)),
        "temperature 0, which is greedy, or the smallest normal"
    );
    assert!(
        !admits(&sampled(3, 1, 0)) && !admits(&sampled(3, 0x007f_ffff, 0)),
        "a positive subnormal temperature"
    );
    assert!(!admits(&request(0, 0)), "no prompt");
    assert_eq!(
        StepRule::<Ops>::max_steps_exec(&one, &request(3, 0)),
        Some(12),
        "3 prompt rows, then 10 outputs"
    );
    let mut huge = request(1, 0);
    huge.inputs[0].data.shape = vec![u64::MAX];
    assert_eq!(StepRule::<Ops>::max_steps_exec(&one, &huge), None);
}

/// Admission reads every integer of the prompt: each must be a token of the rule's vocabulary, 10
/// here, in whatever integer format and place it stands. A list of single integers may have a
/// second dimension of one; two integers a row, a number format that is no integer, and bytes that
/// do not fill the shape are refused.
#[test]
fn a_prompt_token_id_outside_the_vocabulary_is_refused() {
    let mut w1 = LINKS.to_vec();
    w1.push(10);
    let one = <Rule as DecodeSpec<Ops>>::of_words(&w1).expect("seventeen words");
    let admits = |data: TensorData| {
        let mut q = request(1, 0);
        q.inputs[0].data = data;
        StepRule::<Ops>::admits(&one, &q)
    };
    let of_i32s = |w: &[i32]| TensorData {
        codec: TensorCodec::Int(WordKindData::I32),
        shape: vec![w.len() as u64],
        bytes: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
    };
    assert!(
        admits(TensorData::of_u32s(&[0, 5, 9])) && admits(of_i32s(&[0, 5, 9])),
        "the largest token stands last"
    );
    assert!(
        !admits(TensorData::of_u32s(&[0, 5, 10])),
        "the vocabulary itself stands last"
    );
    assert!(
        !admits(TensorData::of_u32s(&[0, 10, 5]))
            && !admits(TensorData::of_u32s(&[0, u32::MAX, 5])),
        "in the middle"
    );
    assert!(!admits(TensorData::of_u32s(&[10, 0, 5])), "the first token");
    assert!(
        !admits(of_i32s(&[0, 5, -1])) && !admits(of_i32s(&[-1])),
        "a negative integer"
    );
    let shaped = |shape: &[u64]| TensorData {
        shape: shape.to_vec(),
        ..TensorData::of_u32s(&[1, 2, 3, 4])
    };
    assert!(
        admits(shaped(&[4])) && admits(shaped(&[4, 1])),
        "one integer a row"
    );
    assert!(
        !admits(shaped(&[2, 2])) && !admits(shaped(&[1, 4])) && !admits(shaped(&[3])),
        "not one integer a row"
    );
    // One byte past the last token: each row, cut from the bytes, is still a token, but the prompt
    // is not well formed.
    let mut long = TensorData::of_u32s(&[1, 2, 3, 4]);
    long.bytes.push(0);
    assert!(!admits(long), "a byte past the last token");
    let table = TensorCodec::Table(coral_spec::model::value::CodecIx(0));
    assert!(
        !admits(TensorData {
            codec: table,
            ..TensorData::of_u32s(&[1, 2])
        }),
        "no integers"
    );
}

fn int(kind: WordKindData, bytes: Vec<u8>) -> TensorData {
    TensorData {
        codec: TensorCodec::Int(kind),
        shape: vec![1],
        bytes,
    }
}

/// A fed row is in the input node's format: the rule compares the numbers, not the bytes.
#[test]
fn fed_tokens_compare_numbers_not_bytes() {
    use coral_decode_rules::token::shared::token_feed_check;
    let out = int(WordKindData::I64, 5i64.to_le_bytes().to_vec());
    let fed = int(WordKindData::I32, 5i32.to_le_bytes().to_vec());
    assert!(
        token_feed_check(&[Some(out.as_ref())], &[None], &[fed.as_ref()], 10),
        "an i64 5 fed as an i32 5"
    );
    let wide = int(WordKindData::I64, 0xffff_ffffi64.to_le_bytes().to_vec());
    let wraps = int(WordKindData::I32, (-1i32).to_le_bytes().to_vec());
    assert!(
        !token_feed_check(&[Some(wide.as_ref())], &[None], &[wraps.as_ref()], 1 << 32),
        "the same low bytes, other numbers"
    );
    let other = int(WordKindData::I32, 6i32.to_le_bytes().to_vec());
    assert!(
        !token_feed_check(&[Some(out.as_ref())], &[None], &[other.as_ref()], 10),
        "another token"
    );
}

/// Node `n`, read at the step itself.
fn now(n: u64) -> coral_graph_ir::data::InputData {
    use coral_graph_ir::{data::*, ids::NodeIx};
    InputData {
        source: NodeIdData {
            base: NodeIx(n),
            sub: 0,
        },
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    }
}

/// One node whose op is row 0, `coral/sample` over 10 tokens. `kinds` are the kinds of the graph's
/// ops. The node reads logits at node 9, and the settings and the position that `LINKS` names.
fn sample_deployment(
    kinds: Vec<coral_graph_ir::data::OpKindData>,
) -> coral_plan_ir::data::DeploymentData {
    use coral_graph_ir::data::*;
    use coral_plan_ir::data::*;
    DeploymentData {
        policy: PolicyData {
            ops: vec![RegisteredSpec {
                id: "coral/sample".into(),
                attributes: vec![10],
            }],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: GraphData {
            nodes: vec![NodeData {
                op: 0,
                inputs: vec![now(9), now(LINKS[10]), now(LINKS[9])],
            }],
            kinds,
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![],
        plans: vec![],
    }
}

/// The rule's output must be a discrete `coral/sample` node; each other case is refused by its own
/// words.
#[test]
fn the_output_node_must_be_a_discrete_sample() {
    use coral_decode_rules::token::rule::emits_sample_check;
    use coral_graph_ir::data::OpKindData;
    assert_eq!(
        emits_sample_check(&sample_deployment(vec![OpKindData::Discrete]), 0, 10),
        Ok(())
    );
    assert_eq!(
        emits_sample_check(&sample_deployment(vec![]), 0, 10),
        Err("the rule's output node has an op with no kind")
    );
    assert_eq!(
        emits_sample_check(&sample_deployment(vec![OpKindData::Continuous]), 0, 10),
        Err("the coral/sample op is not marked discrete in the graph")
    );
    assert_eq!(
        emits_sample_check(&sample_deployment(vec![OpKindData::Discrete]), 0, 11),
        Err("the rule's vocabulary is not the coral/sample op's")
    );
}

/// Control: **a draft token is never emitted**. The drafter's own operation, the first of the
/// largest logits, reads no setting of a request and names a token where the sampler names none. A
/// graph whose output node has that operation is refused, with the sampler's three inputs and with
/// its own one.
#[test]
fn a_draft_token_is_no_output() {
    use coral_decode_rules::token::rule::emits_sample_check;
    use coral_graph_ir::data::OpKindData;
    let mut d = sample_deployment(vec![OpKindData::Discrete]);
    d.policy.ops[0].id = "coral/first-largest".into();
    let refused = Err("the rule's output node is not a coral/sample op");
    assert_eq!(emits_sample_check(&d, 0, 10), refused);
    d.reference_graph.nodes[0].inputs.truncate(1);
    assert_eq!(emits_sample_check(&d, 0, 10), refused);
}

/// `sample_deployment` with four nodes: the sampler, a node with the op of row 1, and the position
/// leaf and the settings leaf that `LINKS` names, whose values come in from outside. `other` is the
/// kind of row 1.
fn whole_deployment(
    other: coral_graph_ir::data::OpKindData,
) -> coral_plan_ir::data::DeploymentData {
    use coral_graph_ir::data::*;
    let mut d = sample_deployment(vec![OpKindData::Discrete, other, OpKindData::ClientInput]);
    for op in [1, 2, 2] {
        d.reference_graph
            .nodes
            .push(NodeData { op, inputs: vec![] });
    }
    d
}

/// Control: **the sampler must read the request's own settings and position**. A graph is refused
/// if its sampler takes its settings from another node, such as a weight, or from an earlier step,
/// or if it has the two leaves the wrong way round: the client's temperature would be ignored.
#[test]
fn the_sampler_reads_the_rules_own_leaves() {
    use coral_graph_ir::data::{InputData, OpKindData};
    let mut w = LINKS.to_vec();
    w.push(10);
    w[8] = 0;
    let (settings, position) = (LINKS[10], LINKS[9]);
    let with = |inputs: Vec<InputData>| {
        let mut d = whole_deployment(OpKindData::Weight);
        d.reference_graph.nodes[0].inputs = inputs;
        <Rule as DecodeSpec<Ops>>::check_matches_deployment(&w, &d)
    };
    let second = Err("the second input of the coral/sample node is not the rule's settings leaf at the step itself");
    let third = Err("the third input of the coral/sample node is not the rule's position leaf at the step itself");
    assert_eq!(with(vec![now(9), now(settings), now(position)]), Ok(()));
    assert_eq!(
        with(vec![now(9), now(4), now(position)]),
        second,
        "settings from another node"
    );
    assert_eq!(
        with(vec![now(9), now(position), now(settings)]),
        second,
        "the two exchanged"
    );
    assert_eq!(
        with(vec![now(9), now(settings), now(4)]),
        third,
        "a place from another node"
    );
    let before = InputData {
        lo: 1,
        hi: Some(2),
        ..now(settings)
    };
    assert_eq!(
        with(vec![now(9), before, now(position)]),
        second,
        "the settings of the step before"
    );
    let all = InputData {
        hi: None,
        ..now(settings)
    };
    assert_eq!(
        with(vec![now(9), all, now(position)]),
        second,
        "the settings of all steps so far"
    );
    let mut slice = now(settings);
    slice.source.sub = 1;
    assert_eq!(
        with(vec![now(9), slice, now(position)]),
        second,
        "a part of the settings"
    );
    let three = Err("the coral/sample node does not have three inputs");
    assert_eq!(with(vec![now(9), now(settings)]), three);
    assert_eq!(
        with(vec![now(9), now(settings), now(position), now(9)]),
        three
    );
}

/// Control: **the leaves that the rule's words name must come in from outside**, and be two. Node 1
/// is a weight: a rule that calls it the settings leaf, with a sampler that reads it, would give
/// every client the weight's temperature.
#[test]
fn the_rules_leaves_come_in_from_outside() {
    use coral_graph_ir::data::OpKindData;
    let with = |settings: u64, position: u64| {
        let mut w = LINKS.to_vec();
        w.push(10);
        (w[8], w[9], w[10]) = (0, position, settings);
        let mut d = whole_deployment(OpKindData::Weight);
        d.reference_graph.nodes[0].inputs = vec![now(9), now(settings), now(position)];
        <Rule as DecodeSpec<Ops>>::check_matches_deployment(&w, &d)
    };
    assert_eq!(with(3, 2), Ok(()));
    assert_eq!(
        with(1, 2),
        Err("the rule's settings leaf is not a value that comes in from outside")
    );
    assert_eq!(
        with(3, 1),
        Err("the rule's position leaf is not a value that comes in from outside")
    );
    assert_eq!(
        with(7, 2),
        Err("the rule's settings leaf is not a value that comes in from outside"),
        "not in the graph"
    );
    assert_eq!(
        with(2, 2),
        Err("the rule's settings leaf and its position leaf are one node")
    );
}

/// Word 13 turns the feed edge on: words 14 and 15 name the edge and the joining node, and the edge
/// reads the output node.
#[test]
fn the_feed_tokens_name_the_edge_and_the_joining_node() {
    let links = |w: &[u64]| <Rule as DecodeSpec<Ops>>::links_exec(w);
    let mut w = LINKS.to_vec();
    w.push(10);
    (w[14], w[15]) = (8, 4);
    assert!(links(&w).feed.is_none(), "the host feeds every step");
    w[13] = 1;
    let feed = links(&w).feed.expect("a feed edge");
    assert_eq!((feed.edge, feed.join.0, feed.from.0), (8, 4, 7));
}

/// Node 0 is a `coral/sample` op, and node 1 the op `join` with words `words`: the deployment of a
/// rule whose joining node is node 1. The vocabulary is 10.
fn feeding_deployment(join: &str, words: &[u64]) -> coral_plan_ir::data::DeploymentData {
    use coral_graph_ir::data::*;
    let mut d = whole_deployment(OpKindData::Continuous);
    d.policy.ops.push(RegisteredSpec {
        id: join.into(),
        attributes: words.to_vec(),
    });
    d
}

/// Control: with a feed edge the joining node must be a `coral/feed-word` op over the rule's
/// vocabulary. A lookup reads two inputs as well, and is refused; without a feed edge the rule asks
/// nothing of that node.
#[test]
fn the_joining_node_must_be_a_feed_token_op() {
    let check = |w: &[u64], d: &_| <Rule as DecodeSpec<Ops>>::check_matches_deployment(w, d);
    let mut w = LINKS.to_vec();
    w.push(10);
    (w[8], w[13], w[14], w[15]) = (0, 1, 8, 1);
    assert_eq!(
        check(&w, &feeding_deployment("coral/feed-word", &[10])),
        Ok(())
    );
    let lookup = feeding_deployment("coral/lookup", &[1, 10, 1]);
    assert_eq!(
        check(&w, &lookup),
        Err("the rule's joining node is not a coral/feed-word op")
    );
    let other = feeding_deployment("coral/feed-word", &[11]);
    assert_eq!(
        check(&w, &other),
        Err("the rule's vocabulary is not the coral/feed-word op's")
    );
    let none = feeding_deployment("coral/feed-word", &[0]);
    assert_eq!(
        check(&w, &none),
        Err("the coral/feed-word op's words are refused")
    );
    let mut d = feeding_deployment("coral/feed-word", &[10]);
    d.policy.ops.pop();
    assert_eq!(
        check(&w, &d),
        Err("the rule's joining node has an op that is not in the table")
    );
    w[15] = 4;
    assert_eq!(
        check(&w, &d),
        Err("the rule's joining node is not in the graph")
    );
    w[13] = 0;
    assert_eq!(check(&w, &lookup), Ok(()));
}
