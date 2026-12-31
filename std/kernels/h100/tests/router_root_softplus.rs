//! DeepSeek-V4-Flash's two routers: what each launch gets, the values, and which facts it asks for
//! and leaves, written here by hand from `dsv4_topk.py` and `topk_softplus_sqrt_kernels.cuh`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::contracts::rows::router_root_softplus::{
    expert_to_255, router_by_token, router_choice, router_on_each, router_root_softplus,
    router_weights,
};
use coral_kernel_h100::declared::declared;
use coral_plan_schema::data::*;
use given::{given, sorted, Given};
use hand::*;
use VarWire::Dim;
use WordKindWire::I32 as Int;

/// The tokens that the model knows.
const VOCAB: i64 = 129_280;

/// 1.5 as the kernels get it.
fn factor() -> u32 {
    1.5f32.to_bits()
}

/// That each of the first `words` words of buffer `name` is from 0 to below `limit`.
fn below(of: &Given, name: &str, words: i64, limit: i64) -> Vec<String> {
    let id = |by| (by, word(of.buffer(name), Int, sum(0, &[(1, Dim(0))])));
    sorted(&[
        all(&[size(words)], &[], with(size(0), &[id(1)])),
        all(&[size(words)], &[], with(size(limit - 1), &[id(-1)])),
    ])
}

fn sorted_lines(mut lines: Vec<String>) -> Vec<String> {
    lines.sort();
    lines
}

/// That the six numbers of a row differ.
fn differ(of: &Given, rows: i64) -> String {
    differ_in(of, "ids", rows)
}

/// The same of the list `ids`.
fn differ_in(of: &Given, ids: &str, rows: i64) -> String {
    let choice = (
        1,
        word(of.buffer(ids), Int, sum(0, &[(6, Dim(0)), (1, Dim(1))])),
    );
    sorted(&[AssertWire::Distinct {
        rank: 2,
        bounds: vec![size(rows), size(6)],
        guards: vec![],
        value: with(sum(0, &[(256, Dim(0))]), &[choice]),
    }])
    .remove(0)
}

#[test]
fn six_experts_by_score_and_bias() {
    for rows in [1, 7, 32, 512] {
        let of = given!(router_root_softplus, 0, rows).expect("a contract");
        let launch = format!(
            "v4_topk6_f32_e256 [{rows}, 1, 1] after []: gating_output_ptr=logits correction_bias_ptr=bias topk_weights_ptr=weights topk_ids_ptr=ids routed_scaling_factor={}",
            factor()
        );
        assert_eq!(of.launches(), [launch]);
        assert_eq!(
            of.touches(0),
            [vec!["bias", "logits"], vec!["ids", "weights"]]
        );
        let ids = "coral/routed-choice[256 6](logits, bias)";
        assert_eq!(
            of.values(),
            [
                format!("ids = {ids}"),
                format!("weights = coral/routed-weights[256 6 15 10 1](logits, {ids})")
            ]
        );
        let left = sorted(&of.contract.events[0].int_post);
        let range = below(&of, "ids", 6 * rows as i64, 256);
        assert!(
            range
                .iter()
                .chain([&differ(&of, rows as i64)])
                .all(|f| left.contains(f))
                && left.len() == 3,
            "it leaves {left:#?}"
        );
    }
}

/// The table's kernel reads where a token and a number say, in every captured row, and checks
/// neither. It is given each row's six numbers by a launch before it, which keeps them below 256;
/// the table's own format has no others. What the numbers are is asked of the first launch and by
/// the second. They need not differ, which is the table's affair.
#[test]
fn six_experts_by_a_table_are_kept_in_range() {
    for rows in [1, 7, 32, 512] {
        let of = given!(router_by_token, 0, rows).expect("a contract");
        let launches = [
            format!(
                "v4_table_rows_i32 [{rows}, 1, 1] after []: tok=tok table=table chosen=chosen rows=row_numbers width=6 mask=255"
            ),
            format!(
                "v4_table_topk6_f32_e256 [{}, 1, 1] after [0]: input=logits output=weights indices=ids num_rows={rows} num_experts=256 routed_scaling_factor={} \
                 input_ids=row_numbers tid2eid=chosen",
                rows.div_ceil(4),
                factor()
            ),
        ];
        assert_eq!(of.launches(), launches);
        assert_eq!(
            of.touches(0),
            [vec!["table", "tok"], vec!["chosen", "row_numbers"]]
        );
        assert_eq!(
            of.touches(1),
            [
                vec!["chosen", "logits", "row_numbers"],
                vec!["ids", "weights"]
            ]
        );
        let ids = "coral/lookup[1 129280 6](tok, table)";
        assert_eq!(
            of.values(),
            [
                format!("ids = {ids}"),
                format!("weights = coral/routed-weights[256 6 15 10 1](logits, {ids})")
            ]
        );
        // Beside the tokens' range only that the live rows are between none and all.
        let of_words = |f: &String| !f.ends_with("words: [] } }");
        let (words, live): (Vec<_>, Vec<_>) = of.asks(0).into_iter().partition(of_words);
        assert_eq!(
            (words, live.len()),
            (below(&of, "tok", rows as i64, VOCAB), 2)
        );
        let (left, asked) = (sorted(&of.contract.events[0].int_post), of.asks(1));
        let kept = below(&of, "chosen", 6 * rows as i64, 256);
        assert!(
            left.len() == 4 && kept.iter().all(|f| left.contains(f)),
            "it leaves {left:#?}"
        );
        assert!(left.iter().all(|f| asked.contains(f)), "it asks {asked:#?}");
        // Planted: a number more is another fact.
        assert!(!below(&of, "chosen", 6 * rows as i64, 257)
            .iter()
            .all(|f| left.contains(f)));
        assert_eq!(
            sorted(&of.contract.events[1].int_post),
            below(&of, "ids", 6 * rows as i64, 256)
        );
    }
}

/// On several cards: the first one's choice is the launch of both, and its weights are no value.
#[test]
fn a_choice_alone_is_the_launch_of_both() {
    for rows in [1, 7, 32, 512] {
        let of = given!(router_choice, 0, rows).expect("a contract");
        let both = given!(router_root_softplus, 0, rows).expect("a contract");
        assert_eq!(
            of.launches()[0],
            both.launches()[0].replace("weights_ptr=weights", "weights_ptr=unused")
        );
        assert_eq!(
            of.touches(0),
            [vec!["bias", "logits"], vec!["ids", "unused"]]
        );
        assert_eq!(
            of.values(),
            ["ids = coral/routed-choice[256 6](logits, bias)"]
        );
        let left = sorted(&of.contract.events[0].int_post);
        let range = below(&of, "ids", 6 * rows as i64, 256);
        assert!(
            range
                .iter()
                .chain([&differ(&of, rows as i64)])
                .all(|f| left.contains(f))
                && left.len() == 3
        );
    }
}

/// Each of four cards by itself: the launch of both on each, over its own buffers. The list of each
/// is the choice by card 0's scores, in range and of six different ones; its weights are by its own
/// scores; and the bias of a later card is a mirror of card 0's, which the launch there reads.
#[test]
fn each_card_that_chooses_has_the_launch_of_both() {
    for rows in [1, 7, 32, 512] {
        let of = given!(router_on_each, 0, rows).expect("a contract");
        let one = given!(router_root_softplus, 0, rows).expect("a contract");
        let on = |q: usize| {
            let named = ["logits", "bias", "weights", "ids"];
            let line = named.iter().fold(one.launches()[0].clone(), |l, n| {
                l.replace(&format!("={n}"), &format!("={n}@{q}"))
            });
            line.replace(": ", &format!(": {q}: "))
        };
        assert_eq!(of.launches(), [0, 1, 2, 3].map(on));
        for q in 0..4 {
            let [bias, logits, ids, weights] =
                ["bias", "logits", "ids", "weights"].map(|n| format!("{n}@{q}"));
            assert_eq!(
                of.touches(q),
                [
                    vec![bias.as_str(), logits.as_str()],
                    vec![ids.as_str(), weights.as_str()]
                ]
            );
            let left = sorted(&of.contract.events[q].int_post);
            let mut said = below(&of, &ids, 6 * rows as i64, 256);
            said.push(differ_in(&of, &ids, rows as i64));
            assert_eq!(left, sorted_lines(said));
        }
        let choice = "coral/routed-choice[256 6](logits@0, bias@0)";
        let values: Vec<String> = (0..4)
            .map(|q| format!("ids@{q} = {choice}"))
            .chain((0..4).map(|q| {
                format!("weights@{q} = coral/routed-weights[256 6 15 10 1](logits@{q}, {choice})")
            }))
            .collect();
        assert_eq!(of.values(), values);
        let ports: Vec<_> = of
            .contract
            .inputs
            .iter()
            .map(|p| (of.name(p.view.cells[0].buffer.0), p.mirror))
            .collect();
        let logits = ["logits@0", "logits@1", "logits@2", "logits@3"].map(|n| (n, None));
        let bias = [
            ("bias@0", None),
            ("bias@1", Some(4)),
            ("bias@2", Some(4)),
            ("bias@3", Some(4)),
        ];
        assert_eq!(ports, [logits, bias].concat());
    }
}

/// The weights of a choice that came from another card: nothing is asked of what came, and vLLM's
/// kernel is given numbers that are kept below 256 by the launch in front of it.
#[test]
fn the_weights_of_a_choice_that_came_ask_nothing_of_it() {
    for rows in [1, 7, 32, 512] {
        let of = given!(router_weights, 0, rows).expect("a contract");
        let all = 6 * rows;
        let launches = [
            format!(
                "v4_expert_constants_i32 [1, 1, 1] after []: locks=zeros own=row_numbers factors=zeros+{} num_locks={all} experts={rows} count={rows}",
                4 * all
            ),
            format!(
                "ind_2e3ec014_sm90 [{}, 1, 1] after [0]: in_ptr0=zeros in_ptr1=zeros in_ptr2=zeros in_ptr3=ids out_ptr0=chosen ks0=1 ks1=256 xnumel={all}",
                all.div_ceil(2048)
            ),
            format!(
                "v4_table_topk6_f32_e256 [{}, 1, 1] after [0, 1]: input=logits output=weights indices=again num_rows={rows} num_experts=256 routed_scaling_factor={} \
                 input_ids=row_numbers tid2eid=chosen",
                rows.div_ceil(4),
                factor()
            ),
        ];
        assert_eq!(of.launches(), launches);
        assert_eq!(
            of.values(),
            ["weights = coral/routed-weights[256 6 15 10 1](logits, ids)"]
        );
        // The zeros and the rows' numbers are no layer's own: one launch a step makes them.
        assert_eq!(
            router_weights::variant(0, ROWS, rows)
                .expect("a row")
                .once(),
            Ok(1)
        );
        assert_eq!(of.touches(1), [vec!["ids", "zeros"], vec!["chosen"]]);
        assert_eq!(
            of.touches(2),
            [
                vec!["chosen", "logits", "row_numbers"],
                vec!["again", "weights"]
            ]
        );
        // Of the numbers that came no launch asks anything.
        let ids = of.buffer("ids");
        let of_ids = |f: &AssertWire| matches!(f, AssertWire::AllHold { conclusion: c, .. } if c.words.iter().any(|(_, w)| w.buffer.0 == ids));
        assert!(!of
            .contract
            .events
            .iter()
            .flat_map(|e| &e.int_pre)
            .any(of_ids));
        let kept = below(&of, "chosen", all as i64, 256);
        assert_eq!(sorted(&of.contract.events[1].int_post), kept);
        assert!(
            kept.iter().all(|f| of.asks(2).contains(f)),
            "it asks {:#?}",
            of.asks(2)
        );
    }
}

/// The format of the table has the numbers that the small launch leaves as they are, and no more:
/// with a wider one the operation would name another expert than the kernel takes.
#[test]
fn the_table_holds_just_the_experts() {
    let table = declared("router_by_token", 0, &[8]).expect("the card has it");
    let bounds: Vec<_> = table
        .codecs
        .iter()
        .filter(|(_, (id, _))| *id == "coral/i64-within")
        .map(|c| &c.1 .1)
        .collect();
    assert_eq!(bounds, [&vec![Some(0), Some(255)]]);
    assert!(
        table.codecs.iter().all(|(_, (id, _))| *id != "coral/i64"),
        "the table is read in one format"
    );
    assert_eq!(expert_to_255.words(), [0, 255]);
}

/// Planted, one at a time: each is another launch.
#[test]
fn a_launch_changed_in_one_place_is_named() {
    let good = given!(router_by_token, 0, 8).expect("a contract");
    let faults: [(&str, ArgWire); 4] = [
        // The rows' own numbers for the experts'; the next row's scores; a row more; experts of
        // another model.
        ("tid2eid", pointer(good.buffer("row_numbers"), 0)),
        ("input", pointer(good.buffer("logits"), 4 * 256)),
        ("num_rows", int(9)),
        ("num_experts", int(384)),
    ];
    for (name, arg) in faults {
        let mut bad = good.clone();
        let at = bad.builds[1]
            .params
            .iter()
            .position(|p| p.name == name)
            .expect("a slot of the build");
        bad.contract.events[1].launches[0].args[at] = arg;
        assert_ne!(bad.launches(), good.launches(), "{name}");
    }
}
