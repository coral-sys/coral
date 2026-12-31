//! **An operator that takes some of several is a decision** (`OpKind::Discrete`), whatever list it
//! stands in. The claim asks of decisions alone that several devices which each make one hold the
//! same numbers (`emitted_decisions_match`), and it goes by the kind. So an operator that chose and
//! called itself `Continuous` would be asked by nobody, and nothing else would notice. Each
//! operator of the linked lists is sorted here by hand, and a new one is red until its author has
//! said which it is.
use coral_qwen36_h100_fp8_session::H100Qwen36Fp8;
use coral_rewrite_deepseek4::lists::V4Operators;
use coral_op_dense::operators::DenseOperators;
use coral_graph_ir::plugin::list::IdList;
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_serving::RootPicks;
use coral_spec::model::graph::OpKind;

/// Those that take some of several: a token, an expert, an entry. Each with words that it accepts.
const CHOOSE: [(&str, &[u64]); 7] = [
    ("coral/sample", &[100]),
    ("coral/first-largest", &[100]),
    ("coral/expert-choice", &[8, 2, 0, 1, 1]),
    ("coral/routed-choice", &[8, 2]),
    ("coral/block-choice", &[1, 2, 2, 1, 1]),
    ("coral/block-choice-part", &[1, 2, 2, 1, 1, 1, 2, 0]),
    ("coral/choice-of-parts", &[4, 512]),
];

/// Those that compute or move numbers. `coral/feed-word` gives a token and takes none of several:
/// the step before chose it. The experts' weights are of experts that another operator chose.
const COMPUTE_OR_MOVE: [&str; 64] = [
    "coral/add",
    "coral/affine",
    "coral/attend-block",
    "coral/attend-blocks",
    "coral/attention",
    "coral/attention-rows",
    "coral/attention-scaled",
    "coral/block-entry",
    "coral/concat",
    "coral/conv-shift",
    "coral/conv-step",
    "coral/cut-gated-silu",
    "coral/expert-product",
    "coral/expert-sum",
    "coral/expert-weights",
    "coral/feed-word",
    "coral/fp4-scales",
    "coral/fp4-tiles",
    "coral/gated-delta",
    "coral/gated-delta-read",
    "coral/gated-gelu-tanh",
    "coral/gated-sigmoid",
    "coral/gated-silu",
    "coral/gelu-tanh",
    "coral/grouped-matmul",
    "coral/hadamard",
    "coral/hyper-in",
    "coral/hyper-last",
    "coral/hyper-out",
    "coral/hyper-weights",
    "coral/input",
    "coral/layer-norm",
    "coral/lookup",
    "coral/lookup-back",
    "coral/lookup-in-block",
    "coral/lookup-or-auxiliary",
    "coral/lookup-rows",
    "coral/matmul",
    "coral/mean-rows",
    "coral/mla-attend-latent",
    "coral/mx-codes",
    "coral/mx-scales",
    "coral/quant-fp8-e4m3",
    "coral/quant-mx",
    "coral/repeat-slice",
    "coral/rms-norm",
    "coral/rms-norm-plus-one",
    "coral/rms-scale",
    "coral/rope-cos",
    "coral/rope-sin",
    "coral/rotate",
    "coral/rotate-pairs",
    "coral/rounded-experts",
    "coral/rounded-experts-and-product",
    "coral/routed-weights",
    "coral/scale",
    "coral/section-concat",
    "coral/section-slice",
    "coral/slice",
    "coral/swap-axes",
    "coral/turn-cos",
    "coral/turn-sin",
    "coral/unrotate-pairs",
    "coral/weight",
];

/// What is wrong with the operators of the list `O` by these two sorts, one line each: one that
/// nobody has sorted, and one that chooses and is no decision.
fn wrong<O: OpList>(choose: &[(&str, &[u64])], others: &[&str]) -> Vec<String> {
    let of = |i: usize| {
        let id = O::id_at_exec(i);
        match choose.iter().find(|(name, _)| *name == id) {
            Some((_, words)) => match O::check_at(i, words) {
                Some(OpKind::Discrete) => None,
                Some(_) => Some(format!(
                    "{id} takes some of several, and its kind is no decision"
                )),
                None => Some(format!("{id} refuses the words {words:?}")),
            },
            None if others.contains(&id) => None,
            None => Some(format!(
                "{id} is in neither sort: does it take some of several?"
            )),
        }
    };
    (0..O::len_exec().expect("a short list"))
        .filter_map(of)
        .collect()
}

type Fp8Operators = <H100Qwen36Fp8 as RootPicks>::Operators;

/// All of the three linked lists, which together hold every operator that is sorted here.
#[test]
fn every_operator_that_takes_some_of_several_is_a_decision() {
    let found = [
        wrong::<DenseOperators>(&CHOOSE, &COMPUTE_OR_MOVE),
        wrong::<Fp8Operators>(&CHOOSE, &COMPUTE_OR_MOVE),
        wrong::<V4Operators>(&CHOOSE, &COMPUTE_OR_MOVE),
    ];
    assert_eq!(found, [vec![], vec![], vec![]] as [Vec<String>; 3]);
    let ids = |n: usize, at: fn(usize) -> &'static str| (0..n).map(at).collect::<Vec<_>>();
    let mut linked = ids(
        DenseOperators::len_exec().expect("short"),
        DenseOperators::id_at_exec,
    );
    linked.extend(ids(
        Fp8Operators::len_exec().expect("short"),
        Fp8Operators::id_at_exec,
    ));
    linked.extend(ids(
        V4Operators::len_exec().expect("short"),
        V4Operators::id_at_exec,
    ));
    let gone: Vec<_> = CHOOSE
        .iter()
        .map(|c| c.0)
        .chain(COMPUTE_OR_MOVE)
        .filter(|id| !linked.contains(id))
        .collect();
    assert_eq!(gone, Vec::<&str>::new(), "sorted here, and in no list");
}

/// Planted: an operator that chooses by this file and computes by its own word, and one that nobody
/// has sorted.
#[test]
fn an_operator_that_hides_its_choice_and_one_not_sorted_are_named() {
    let feed: Vec<(&str, &[u64])> = CHOOSE
        .iter()
        .copied()
        .chain([("coral/feed-word", &[100][..])])
        .collect();
    let said = wrong::<DenseOperators>(&feed, &COMPUTE_OR_MOVE);
    assert_eq!(
        said,
        ["coral/feed-word takes some of several, and its kind is no decision"]
    );
    let without: Vec<&str> = COMPUTE_OR_MOVE
        .into_iter()
        .filter(|id| *id != "coral/add")
        .collect();
    let said = wrong::<DenseOperators>(&CHOOSE, &without);
    assert_eq!(
        said,
        ["coral/add is in neither sort: does it take some of several?"]
    );
}
