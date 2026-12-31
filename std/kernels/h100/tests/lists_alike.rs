//! The four cards' own choices of experts held against each other, eight layers a unit: whose list
//! each copy is, what the launches get and what a count of 0 leaves, written here by hand from the
//! two kernels' heads.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::contracts::rows::lists_alike::{lists_alike, one_list_alike};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;
use given::{given, sorted, Given};
use hand::*;
use VarWire::Dim;
use WordKindWire::I32 as Int;

const REQS: i64 = 4;
const CARDS: i64 = 4;
const LISTS: i64 = 8;
const SIZES: [i64; 5] = [1, 8, 32, 192, 2048];

fn at(rows: i64) -> Given {
    given!(lists_alike, 0, rows as usize, ParamIxWire(1), REQS as usize).expect("a contract")
}

/// The first number of card `q`'s list `l` among the gathered ones.
fn place(rows: i64, q: i64, l: i64) -> i64 {
    (q * LISTS + l) * rows * 6
}

/// Behind a 0 in the first card's count, that card `q`'s copy of list `l` holds the first card's
/// numbers in the live rows.
fn alike(of: &Given, rows: i64, q: i64, l: i64) -> Vec<String> {
    let index = |card| sum(place(rows, card, l), &[(6, Dim(0)), (1, Dim(2))]);
    let number = |card, by| (by, word(of.buffer("gathered@0"), Int, index(card)));
    let none = with(size(0), &[(-1, word(of.buffer("unlike@0"), Int, size(0)))]);
    let one = |by| {
        all(
            &[live(ROWS), size(1), size(6)],
            std::slice::from_ref(&none),
            with(size(0), &[number(q, by), number(0, -by)]),
        )
    };
    sorted(&[one(1), one(-1)])
}

/// Card `q`'s count is 0 or more.
fn not_negative(of: &Given, q: i64) -> String {
    let count = word(of.buffer(&format!("unlike@{q}")), Int, size(0));
    sorted(&[all(&[], &[], with(size(0), &[(1, count)]))]).remove(0)
}

/// **Each copy on the first card is of one card's own list**: 32 of them, no two of one input. The
/// plan's check reads whose list a copy is here and nowhere else.
#[test]
fn each_copy_is_of_one_cards_own_list() {
    for rows in SIZES {
        let of = at(rows);
        let (inputs, outputs) = (&of.contract.inputs, &of.contract.outputs);
        assert_eq!(
            (inputs.len(), outputs.len(), of.contract.body.len()),
            (32, 32, 0)
        );
        let mut seen = vec![];
        for o in outputs {
            let OperandWire::Input(p) = o.source else {
                panic!("a copy that is made and not brought")
            };
            let (from, to) = (&inputs[p as usize].view, &o.view);
            let (list, start) = (
                of.name(from.cells[0].buffer.0),
                to.cells[0].offset.linear.constant,
            );
            let (l, q) = list
                .trim_start_matches('l')
                .split_once('@')
                .expect("a list of a card");
            let (l, q): (i64, i64) = (l.parse().expect("its number"), q.parse().expect("its card"));
            assert_eq!(
                (of.name(to.cells[0].buffer.0), start),
                ("gathered@0", 4 * place(rows, q, l)),
                "{list}"
            );
            assert_eq!(
                (from.cells[0].offset.linear.constant, &from.bounds),
                (0, &to.bounds),
                "{list} is whole"
            );
            seen.push((q, l));
        }
        seen.sort_unstable();
        assert_eq!(
            seen,
            (0..CARDS)
                .flat_map(|q| (0..LISTS).map(move |l| (q, l)))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn a_count_of_zero_says_that_every_copy_is_the_first_cards() {
    for rows in SIZES {
        let of = at(rows);
        let left: Vec<String> = of
            .contract
            .events
            .iter()
            .flat_map(|e| sorted(&e.int_post))
            .collect();
        let lists = (1..CARDS).flat_map(|q| (0..LISTS).map(move |l| (q, l)));
        let mut hand: Vec<String> = lists.flat_map(|(q, l)| alike(&of, rows, q, l)).collect();
        hand.extend((0..CARDS).map(|q| not_negative(&of, q)));
        let lacks: Vec<_> = hand.iter().filter(|f| !left.contains(f)).collect();
        assert!(
            lacks.is_empty(),
            "{rows} rows: {} are not left: {:?}\nit leaves {left:#?}",
            lacks.len(),
            lacks.first()
        );
        assert_eq!((hand.len(), left.len()), (52, 52), "nothing more is said");
    }
}

/// The count alone states facts, on each card by one launch, behind the gather and the lists' join.
#[test]
fn only_the_counts_state_a_fact() {
    let of = at(8);
    assert!(of
        .contract
        .events
        .iter()
        .all(|e| e.int_post.is_empty() || e.launches.len() == 1));
    let launches = of.launches();
    assert_eq!(launches.len(), 9, "{launches:#?}");
    for k in 0..4 {
        let (join, count) = (&launches[k], &launches[5 + k]);
        assert!(
            join.starts_with("v4_lists_join_i32 [2, 1, 1]")
                && join.contains(&format!("list7=l7@{k}")),
            "{join}"
        );
        assert!(
            count.starts_with("v4_lists_unlike_i32 [1, 1, 1] after [0, 1, 2, 3, 4]"),
            "{count}"
        );
        assert!(
            count.ends_with("requests=4 cards=4 layers=8 rows=8 top_k=6"),
            "{count}"
        );
    }
    let gather = &launches[4];
    assert!(
        gather.starts_with("nccl_all_gather_w4_vh6_i32") && gather.contains("count=384"),
        "{gather}"
    );
}

/// One layer by itself: each card's first launch is given its one list, and nothing in the place of
/// the other seven; the count goes over one layer.
#[test]
fn one_list_goes_the_same_way() {
    for rows in SIZES {
        let of = given!(
            one_list_alike,
            0,
            rows as usize,
            ParamIxWire(1),
            REQS as usize
        )
        .expect("a contract");
        let launches = of.launches();
        assert_eq!(launches.len(), 9, "{launches:#?}");
        for q in 0..4 {
            let blocks = (6 * rows + 31) / 32;
            let join = format!(
                "v4_lists_join_i32 [{blocks}, 1, 1] after []: {q}: list0=list@{q} joined=joined@{q} numbers={}",
                6 * rows
            );
            assert_eq!(launches[q], join);
            assert_eq!(
                asks_of_words(&of, q),
                there(&of, &format!("list@{q}"), rows),
                "card {q}'s own list is there"
            );
            let count = &launches[5 + q];
            assert!(
                count.starts_with("v4_lists_unlike_i32 [1, 1, 1] after [0, 1, 2, 3, 4]"),
                "{count}"
            );
            assert!(
                count.ends_with(&format!("requests=4 cards=4 layers=1 rows={rows} top_k=6")),
                "{count}"
            );
        }
        let gather = &launches[4];
        assert!(
            gather.contains("0: send=joined@0 recv=gathered@0")
                && gather.contains(&format!("count={}", 6 * rows)),
            "{gather}"
        );
        let from = |o: &OutputWire| {
            let OperandWire::Input(p) = o.source else {
                panic!("a copy that is made and not brought")
            };
            (
                of.name(of.contract.inputs[p as usize].view.cells[0].buffer.0),
                o.view.cells[0].offset.linear.constant,
            )
        };
        let at = |q: i64| 4 * q * rows * 6;
        let copies: Vec<_> = of.contract.outputs.iter().map(from).collect();
        assert_eq!(
            copies,
            [
                ("list@0", at(0)),
                ("list@1", at(1)),
                ("list@2", at(2)),
                ("list@3", at(3))
            ]
        );
        // Two facts a later card, each way one, and each card's count is 0 or more.
        assert_eq!(
            of.contract
                .events
                .iter()
                .map(|e| e.int_post.len())
                .collect::<Vec<_>>(),
            [0, 0, 0, 0, 0, 7, 1, 1, 1]
        );
    }
}

/// What event `n` asks of words in memory: beside it stands what each launch asks of the step's own
/// numbers.
fn asks_of_words(of: &Given, n: usize) -> Vec<String> {
    let words = |f: &&AssertWire| matches!(f, AssertWire::AllHold { conclusion, .. } if !conclusion.words.is_empty());
    sorted(
        &of.contract.events[n]
            .int_pre
            .iter()
            .filter(words)
            .cloned()
            .collect::<Vec<_>>(),
    )
}

/// Every number of the list `name` is 0 or more, in the form in which `router_on_each` leaves it.
fn there(of: &Given, name: &str, rows: i64) -> Vec<String> {
    let number = word(of.buffer(name), Int, sum(0, &[(1, Dim(0))]));
    sorted(&[all(&[size(6 * rows)], &[], with(size(0), &[(1, number)]))])
}

/// The first launch of each card asks of each of its eight lists that it is there, and no launch
/// asks it of another card's.
#[test]
fn each_card_asks_for_its_own_lists() {
    for rows in SIZES {
        let of = at(rows);
        for q in 0..4 {
            let mut asked: Vec<_> = (0..LISTS)
                .flat_map(|l| there(&of, &format!("l{l}@{q}"), rows))
                .collect();
            asked.sort();
            assert_eq!(asks_of_words(&of, q), asked, "card {q}");
        }
        assert!(
            asks_of_words(&of, 4).is_empty(),
            "a gather asks nothing of what it sends"
        );
    }
}
