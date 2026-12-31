//! **The token rule with draft tokens against a reference**: the same answers as one token at a
//! time, for every way that draft tokens can match or not. The reference judges a record by itself:
//! the draft tokens before the first mismatch count, with one token more.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

use coral_decode_rules::token::counted::outputs;
use coral_decode_rules::token::sample_one::{vocab_of_words, SampleOne};
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::sample::Sample;
use coral_spec::model::value::RuleIx;
use coral_graph_ir::operators;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_runtime_plugin::plugin::step_rule::{
    Advance, Candidates, Commit, CommitOutput, Ending, StepRule,
};
use coral_runtime_plugin::plugin::{NamedTensor, Request, TensorData, TensorRef};
use coral_spec::serving::request::ReqId;
use vstd::prelude::Ghost;

operators! {
    type Ops = [Sample, FeedToken];
    struct Held;
}
type Rule = SampleOne<Ops, Held>;

/// `SampleOne`'s words: the sixteen link words, where word 7 says that the host puts the tokens in,
/// and a vocabulary of 7.
const WORDS: [u64; 17] = [0, 0, 0, 1, 1, 0, 0, 1, 7, 2, 3, 5, 2, 0, 0, 0, 7];
/// The most steps of a record of [`wide`].
const WIDTH: usize = 4;

/// [`WORDS`], followed by the most steps of a record.
fn with_steps(steps: u64) -> Vec<u64> {
    [&WORDS[..], &[steps]].concat()
}

fn wide() -> Rule {
    <Rule as DecodeSpec<Ops>>::of_words(&with_steps(4)).expect("seventeen words and the steps")
}

fn one() -> Rule {
    <Rule as DecodeSpec<Ops>>::of_words(&WORDS).expect("seventeen words")
}

fn tensors(words: &[u32]) -> Vec<TensorData> {
    words.iter().map(|w| TensorData::of_u32s(&[*w])).collect()
}

fn refs(t: &[TensorData]) -> Vec<TensorRef<'_>> {
    t.iter().map(TensorData::as_ref).collect()
}

/// The integers of a tensor.
fn numbers(t: &TensorRef<'_>) -> Vec<i128> {
    let w = t.words().expect("integers");
    (0..w.len()).map(|i| w.word(i).expect("in range")).collect()
}

/// What a client gets of a cut.
fn got(x: &CommitOutput) -> Vec<i128> {
    x.chunk
        .iter()
        .flat_map(|c| numbers(&c.data.as_ref()))
        .collect()
}

/// What a rule decides about a record that took `fed` in and gave `outs`: the kept steps, the step
/// and the row that the request continues from, and the kept tokens.
fn judge<R: StepRule<Ops, ReqState = ()>, T>(
    rule: &R,
    fed: &[u32],
    outs: &[u32],
    then: impl Fn(&Advance<'_>, (u32, u32)) -> T,
) -> T {
    let (f, o, last) = (tensors(fed), tensors(outs), tensors(&fed[..1]));
    let (f, o) = (refs(&f), refs(&o));
    let before: Vec<_> = (0..fed.len())
        .map(|j| (j == 0).then(|| last[0].as_ref()))
        .collect();
    let up: Vec<_> = (0u32..).take(fed.len()).map(|j| j.checked_sub(1)).collect();
    let rows: Vec<u32> = (10u32..).take(fed.len()).collect();
    assert!(
        rule.feed_check(&before, &up, &f),
        "the last token and any draft tokens may go in"
    );
    let c = Candidates {
        req: ReqId(1),
        last: &before,
        up: &up,
        fed: Some(&f),
        outs: &o,
        rows: &rows,
        steps: Ghost::assume_new(),
    };
    then(&rule.commit(&c, &mut ()), outputs(&c))
}

/// The reference: how many steps count.
fn counted(fed: &[u32], outs: &[u32]) -> usize {
    (1..fed.len())
        .take_while(|j| fed[*j] == outs[*j - 1])
        .count()
        + 1
}

/// Every list of `n` numbers below `most`.
fn lists(n: usize, most: u32) -> Vec<Vec<u32>> {
    (0..n).fold(vec![vec![]], |all, _| {
        all.iter()
            .flat_map(|l| (0..most).map(move |w| [&l[..], &[w]].concat()))
            .collect()
    })
}

#[test]
fn a_record_keeps_the_steps_before_the_first_mismatch() {
    assert_eq!((wide().width_exec(), one().width_exec()), (4, 1));
    let mut seen = [0; WIDTH + 1];
    for n in 1..=WIDTH {
        for fed in lists(n, 3) {
            for outs in lists(n, 3) {
                let want = counted(&fed, &outs);
                judge(&wide(), &fed, &outs, |a, (first, many)| {
                    assert_eq!((first, many as usize), (0, want), "{fed:?} {outs:?}");
                    assert_eq!(a.kept.as_slice(), (0u32..).take(want).collect::<Vec<_>>());
                    let [next] = a.next.as_slice() else {
                        panic!("{} branches", a.next.as_slice().len())
                    };
                    assert_eq!(
                        (next.candidate as usize, next.row as usize),
                        (want - 1, want + 9)
                    );
                    let words: Vec<_> = a.commit.outputs().iter().flat_map(numbers).collect();
                    assert_eq!(
                        words,
                        outs[..want]
                            .iter()
                            .map(|w| i128::from(*w))
                            .collect::<Vec<_>>()
                    );
                });
                seen[want] += 1;
            }
        }
    }
    assert!(
        seen[1..].iter().all(|k| *k > 0),
        "from one token to four: {seen:?}"
    );
}

/// What a model gives after `words`: any fixed function of all of them.
fn next(words: &[u32]) -> u32 {
    words
        .iter()
        .fold(5u32, |a, w| a.wrapping_mul(31).wrapping_add(*w + 1))
        % 7
}

fn request(most: u32, stop: Option<u32>) -> Request {
    let named = |name: &str, w: &[u32]| NamedTensor {
        name: name.into(),
        data: TensorData::of_u32s(w),
    };
    let mut params = vec![
        named("max_new", &[most]),
        named("sampling", &[0, 0, 0x3f80_0000, 0]),
    ];
    params.extend(stop.map(|w| named("stop", &[w])));
    Request {
        inputs: vec![named("prompt", &[3, 1])],
        params,
        rule: RuleIx(0),
    }
}

/// A whole answer: records of the last token and draft tokens, of which the first
/// `matching(record)` are the model's own, until the rule ends it. Where `matching` gives `None`,
/// the record has no draft tokens.
fn answer<R: StepRule<Ops, ReqState = ()>>(
    rule: &R,
    q: &Request,
    matching: impl Fn(usize) -> Option<usize>,
) -> (Vec<i128>, Ending, usize) {
    assert!(rule.admits(q));
    let mut words = vec![3, 1];
    words.push(next(&words));
    let (mut sent, mut before) = (vec![], 1);
    // The first token comes with the prompt.
    let first = tensors(&words[2..]);
    let cut = rule.cut(
        &Commit::first(ReqId(1), first[0].as_ref(), Ghost::assume_new()),
        q,
        0,
    );
    sent.extend(got(&cut));
    let mut ending = cut.ending;
    for record in 0.. {
        if ending != Ending::GoesOn {
            return (sent, ending, record);
        }
        let mut fed = words[words.len() - 1..].to_vec();
        let old = words[..words.len() - 1].to_vec();
        if let Some(r) = matching(record) {
            for j in 0..WIDTH - 1 {
                let w = next(&[&old[..], &fed[..]].concat());
                fed.push(if j < r { w } else { (w + 1) % 7 });
            }
        }
        let outs: Vec<u32> = (1..=fed.len())
            .map(|n| next(&[&old[..], &fed[..n]].concat()))
            .collect();
        let (many, chunk, end) = judge(rule, &fed, &outs, |a, _| {
            let x = rule.cut(&a.commit, q, before);
            (a.kept.as_slice().len(), got(&x), x.ending)
        });
        words.extend(&outs[..many]);
        before += many as u64;
        sent.extend(chunk);
        ending = end;
    }
    unreachable!("the loop ends with the answer")
}

/// **Draft tokens change how fast an answer comes, not the answer**, whether they match or not, in
/// every order, with a stop token and without, for each length up to the longest here.
#[test]
fn an_answer_with_draft_tokens_is_the_one_without() {
    for most in 1..=11 {
        for stop in [None, Some(0), Some(2), Some(6)] {
            let q = request(most, stop);
            let (want, end, slow) = answer(&one(), &q, |_| None);
            assert_eq!(end, Ending::Done);
            for order in lists(3, 4) {
                let got = answer(&wide(), &q, |r| Some(order[r % 3] as usize));
                assert_eq!(
                    (&got.0, got.1),
                    (&want, end),
                    "most {most}, stop {stop:?}, right {order:?}"
                );
                assert!(got.2 <= slow, "never more records");
            }
            let all = answer(&wide(), &q, |_| Some(3)).2;
            assert!(
                all <= slow.div_ceil(4),
                "all right: four tokens a record, {all} for {slow}"
            );
            assert_eq!(
                answer(&wide(), &q, |_| Some(0)).2,
                slow,
                "all wrong: one token a record"
            );
            assert_eq!(
                answer(&wide(), &q, |_| None),
                (want, end, slow),
                "a record of the last token alone"
            );
        }
    }
}

/// The first token that goes in is the last one that the client got; a draft token in its place is
/// refused.
#[test]
fn only_the_last_token_goes_in_first() {
    let (last, fed) = (tensors(&[4]), tensors(&[5, 6]));
    let before = [Some(last[0].as_ref()), None];
    assert!(!wide().feed_check(&before, &[None, Some(0)], &refs(&fed)));
}

/// Every token that goes in is one of the vocabulary, which has 7 here: a draft token outside it
/// would be looked up past the end of the embedding table.
#[test]
fn a_draft_token_past_the_vocabulary_is_refused() {
    let last = tensors(&[4]);
    let before = [Some(last[0].as_ref()), None, None, None];
    let up = [None, Some(0), Some(1), Some(2)];
    let takes = |words: &[TensorData]| wide().feed_check(&before, &up, &refs(words));
    assert!(
        takes(&tensors(&[4, 0, 6, 6])),
        "the first and the last token"
    );
    for place in 1..WIDTH {
        for bad in [7, 8, u32::MAX] {
            let mut words = [4, 0, 6, 6];
            words[place] = bad;
            assert!(!takes(&tensors(&words)), "{bad} at step {place}");
        }
        let mut two = tensors(&[4, 0, 6, 6]);
        two[place] = TensorData::of_u32s(&[1, 2]);
        assert!(!takes(&two), "two tokens at step {place}");
    }
}

/// To judge draft tokens the rule needs the tokens that went in: words for several steps a record
/// whose steps read their tokens themselves are refused with their own message.
#[test]
fn tokens_read_on_the_device_are_refused() {
    use coral_graph_ir::data::*;
    use coral_plan_ir::data::*;
    use coral_graph_ir::ids::NodeIx;
    let now = |n: u64| InputData {
        source: NodeIdData {
            base: NodeIx(n),
            sub: 0,
        },
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    };
    // The sampler, node 7, reads logits, then the settings and the position, nodes 3 and 2, which
    // come in from outside.
    let mut nodes = vec![
        NodeData {
            op: 0,
            inputs: vec![]
        };
        8
    ];
    nodes[7].inputs = vec![now(6), now(WORDS[10]), now(WORDS[9])];
    (nodes[2].op, nodes[3].op) = (1, 1);
    let d = DeploymentData {
        policy: PolicyData {
            ops: vec![RegisteredSpec {
                id: "coral/sample".into(),
                attributes: vec![7],
            }],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: GraphData {
            nodes,
            kinds: vec![OpKindData::Discrete, OpKindData::ClientInput],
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
    };
    let says = |w: &[u64]| <Rule as DecodeSpec<Ops>>::check_matches_deployment(w, &d);
    assert_eq!((says(&WORDS), says(&with_steps(4))), (Ok(()), Ok(())));
    let mut unfed = WORDS;
    unfed[7] = 0;
    assert_eq!(
        says(&unfed),
        Ok(()),
        "a step may read its token itself, where a record has one"
    );
    let why =
        "with draft tokens the host puts every token in, and no step takes one from the device";
    let mut wide = with_steps(4);
    wide[7] = 0;
    assert_eq!(says(&wide), Err(why));
    let mut fed = with_steps(4);
    fed[13] = 1;
    assert_eq!(
        says(&fed),
        Err(why),
        "the host puts every token in, and a step may take one from the device too"
    );
}

/// **The word for the steps is there only where it says something**, so that two rows that mean the
/// same have the same words: 0 and 1 are refused there, and so is more than the engine counts.
#[test]
fn the_steps_of_a_record_are_two_or_more_where_the_words_name_them() {
    let of = |steps: u64| {
        let rule = <Rule as DecodeSpec<Ops>>::of_words(&with_steps(steps));
        assert_eq!(
            rule.is_some(),
            vocab_of_words(&with_steps(steps)).is_some(),
            "the frontend reads the same words"
        );
        rule.map(|r| r.width_exec())
    };
    assert_eq!((of(2), of(6), of(65_535)), (Some(2), Some(6), Some(65_535)));
    assert_eq!(
        (of(0), of(1), of(65_536), of(u64::MAX)),
        (None, None, None, None)
    );
    let two = [&with_steps(4)[..], &[4]].concat();
    assert!(
        <Rule as DecodeSpec<Ops>>::of_words(&two).is_none(),
        "one such word"
    );
}

/// The words before the word for the steps mean the same with it and without it.
#[test]
fn the_word_for_the_steps_changes_no_link() {
    let links = |w: &[u64]| {
        let l = <Rule as DecodeSpec<Ops>>::links_exec(w);
        (
            l.input_node,
            l.output,
            l.stage,
            l.fed,
            l.feed.is_some(),
            l.kept,
            l.aux_input_kinds.len(),
            l.leaves.len(),
        )
    };
    assert_eq!(links(&with_steps(6)), links(&WORDS));
    assert_eq!(vocab_of_words(&with_steps(6)), Some(7));
}
