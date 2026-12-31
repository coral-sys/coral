//! **Which inputs of a contract place other rows of the call** (`places![..]`), for each kernel
//! here that sorts the rows by expert, held against the contract's own operators: an expert product
//! takes its experts from that input, or from a choice that the call makes from it. A kernel that
//! sorts and names none has nobody's word for its input: the card's table of kernels has to refuse
//! it.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_kernel_h100::contracts::rows::experts_folded_many_fp8::folded_many_experts_fp8;
use coral_kernel_h100::contracts::rows::experts_folded_sorted::folded_sorted_experts;
use coral_kernel_h100::contracts::rows::experts_folded_sorted_fp8::folded_sorted_experts_fp8;
use coral_kernel_h100::contracts::rows::experts_fp4_tiled::sorted_fp4_experts;
use coral_kernel_h100::contracts::rows::experts_halved_live::{
    halved_experts_live, halved_sorted_experts_live,
};
use coral_kernel_h100::contracts::rows::experts_halved_wide::halved_wide_experts_live;
use coral_kernel_h100::contracts::rows::experts_in_two_fp8::experts_in_two_fp8;
use coral_kernel_h100::contracts::rows::experts_routed::routed_experts_live;
use coral_plan_schema::data::{ContractWire, OperandWire};
use coral_plan_schema::ids::ParamIxWire;
use std::collections::BTreeSet;

/// The inputs by which the experts of a call are found, read from what it computes: `kind` names
/// operator `n` of the contract.
fn by_the_operators(c: &ContractWire, kind: &dyn Fn(u64) -> &'static str) -> Vec<u64> {
    let mut out = BTreeSet::new();
    let of_experts = ["coral/expert-product", "coral/rounded-experts-and-product"];
    for node in c.body.iter().filter(|n| of_experts.contains(&kind(n.op))) {
        match node
            .args
            .get(1)
            .expect("an expert product takes the row, the experts and the weights")
        {
            OperandWire::Input(p) => _ = out.insert(*p),
            OperandWire::Body(n) => {
                let choice = &c.body[usize::try_from(*n).expect("a node")];
                assert_eq!(kind(choice.op), "coral/expert-choice");
                let Some(OperandWire::Input(p)) = choice.args.first() else {
                    panic!("the scores are no input")
                };
                out.insert(*p);
            }
            other => panic!("the experts come from {other:?}"),
        }
    }
    out.into_iter().collect()
}

/// Each row of a contract at `$rows` rows: what it names, what its operators say, the contract and
/// its builds.
macro_rules! rows_of {
    ($of:ident, $rows:expr $(, $more:expr)*) => {{
        let mut out = vec![];
        for nth in 0.. {
            let row = match $of::variant(nth, ParamIxWire(0), $rows $(, $more)*) {
                Err("the contract has no such variant") => break,
                row => row.expect("a row"),
            };
            let (c, ops) = (row.contract().expect("a contract"), row.ops().expect("its operators"));
            let kind = |n: u64| ops[usize::try_from(n).expect("an operator")].1;
            let found = by_the_operators(&c, &kind);
            out.push((row.places().expect("its places"), found, c, row.entries().expect("its builds")));
        }
        (stringify!($of), out)
    }};
}

/// A contract's name, and its rows as `rows_of` gives them.
type Named = (
    &'static str,
    Vec<(Vec<u64>, Vec<u64>, ContractWire, Vec<&'static str>)>,
);

/// The kernels that sort, at `rows` rows.
fn sorting(rows: usize) -> [Named; 7] {
    let (requests, most) = (ParamIxWire(1), 32);
    [
        rows_of!(halved_sorted_experts_live, rows, requests, most),
        rows_of!(halved_wide_experts_live, rows, requests, most),
        rows_of!(folded_sorted_experts, rows, requests, most),
        rows_of!(folded_sorted_experts_fp8, rows, requests, most),
        rows_of!(folded_many_experts_fp8, rows, requests, most),
        rows_of!(experts_in_two_fp8, rows, requests, most),
        rows_of!(sorted_fp4_experts, rows, requests, most),
    ]
}

/// The seven that name an input, and its number: DeepSeek V2's experts and V4's, and Qwen3.6's,
/// plain and FP8, whose three contracts take the row and its codes before it.
const NAMED: [(&str, u64); 7] = [
    ("halved_sorted_experts_live", 1),
    ("halved_wide_experts_live", 1),
    ("folded_sorted_experts", 1),
    ("folded_sorted_experts_fp8", 2),
    ("folded_many_experts_fp8", 2),
    ("experts_in_two_fp8", 2),
    ("sorted_fp4_experts", 1),
];

/// The input that kernel `name` names, if it names one.
fn named(name: &str) -> Option<Vec<u64>> {
    NAMED.iter().find(|x| x.0 == name).map(|x| vec![x.1])
}

/// **DeepSeek V2's experts and V4's, and Qwen3.6's, plain and FP8, name the input that their
/// experts come from, and no other**, and no other kernel that sorts names one. None that sorts is
/// left out: they are found by their builds. One that takes each row's experts in the order of the
/// rows names nothing either.
#[test]
fn the_served_kernels_that_sort_name_the_input_of_their_experts() {
    let all = sorting(2048);
    assert_eq!(
        all.each_ref().map(|x| x.1.len()),
        [4, 1, 4, 2, 1, 1, 40],
        "every row of each"
    );
    for (name, rows) in &all {
        for (places, found, ..) in rows {
            assert_eq!(found.len(), 1, "{name}: its experts come from one input");
            assert_eq!(
                places,
                &if named(name).is_some() {
                    found.clone()
                } else {
                    vec![]
                },
                "{name}"
            );
        }
    }
    let sorts = |builds: &[&[&coral_plan_schema::binary::Binary]]| {
        builds
            .iter()
            .any(|row| row.iter().any(|b| b.entry.contains("moe_sort")))
    };
    let kernels = coral_kernel_h100::contracts::ALL
        .iter()
        .flat_map(|x| x.iter());
    let by_build: BTreeSet<&str> = kernels
        .filter(|(_, builds)| sorts(builds))
        .map(|x| x.0)
        .collect();
    assert_eq!(by_build, all.iter().map(|x| x.0).collect());
    let (name, in_order) = rows_of!(halved_experts_live, 2, ParamIxWire(1), 2);
    assert!(
        !in_order.is_empty() && in_order.iter().all(|r| r.0.is_empty() && r.1.len() == 1),
        "{name}"
    );
}

/// **The unit that chooses and sorts in one launch names the scores that it chooses from**, its
/// second input, at each step size that it takes, and the card's table says the same. No sorting
/// build of vLLM's tells it from the others, so it is asked by name.
#[test]
fn the_unit_that_chooses_and_sorts_names_its_scores() {
    for rows in [2, 3, 4, 8, 16, 24, 32, 48, 64, 96, 128] {
        let (name, all) = rows_of!(routed_experts_live, rows, ParamIxWire(1), 32);
        assert_eq!(all.len(), 3, "{name}");
        for (nth, (places, found, ..)) in all.into_iter().enumerate() {
            assert_eq!(
                (&places, &found),
                (&vec![1], &vec![1]),
                "{name}, {rows} rows"
            );
            let said = coral_kernel_h100::declared::declared(name, nth as u64, &[rows as i64, 32]);
            assert_eq!(
                said.map(|d| d.placement_ports),
                Some(places),
                "{name}, {rows} rows, by the table"
            );
        }
    }
}

/// **One contract has one answer**: no two rows of the kernels that sort give the same contract
/// with the same builds and name other inputs. A row of any other kernel has no sorting build ([the
/// test above ](the_served_kernels_that_sort_name_the_input_of_their_experts)), so its launches are
/// none of these. So a plan cannot choose between two declarations of what it runs to be asked
/// less.
#[test]
fn no_two_declarations_of_one_contract_name_other_inputs() {
    let sizes = [1, 8, 32, 64, 256, 512, 1024, 2048, 4096];
    let all: Vec<_> = sizes
        .into_iter()
        .flat_map(sorting)
        .flat_map(|x| x.1)
        .collect();
    assert_eq!(all.len(), 53 * sizes.len(), "every row at every size");
    for (n, a) in all.iter().enumerate() {
        for b in &all[n + 1..] {
            assert!(
                (&a.2, &a.3) != (&b.2, &b.3) || a.0 == b.0,
                "one contract, {:?} and {:?}",
                a.0,
                b.0
            );
        }
    }
}

/// **What startup is handed for these seven**, by the kernel's own declaration at each row: one
/// input, which shows the buffer `ids`. Nothing of a plan goes in, so a plan cannot ask for more;
/// that one whose contract shows another table there is refused, is startup's to say.
#[test]
fn a_declaration_of_a_kernel_that_sorts_names_the_experts_alone() {
    let kernels: [((&str, u64), u64, coral_plan_schema::declared::DeclaredFn); 7] = [
        (NAMED[0], 4, halved_sorted_experts_live::declared),
        (NAMED[1], 1, halved_wide_experts_live::declared),
        (NAMED[2], 4, folded_sorted_experts::declared),
        (NAMED[3], 2, folded_sorted_experts_fp8::declared),
        (NAMED[4], 1, folded_many_experts_fp8::declared),
        (NAMED[5], 1, experts_in_two_fp8::declared),
        (NAMED[6], 40, sorted_fp4_experts::declared),
    ];
    for ((name, ids), rows, declared) in kernels {
        for row in 0..rows {
            let d = declared(row, &[2048, 32])
                .unwrap_or_else(|| panic!("{name}, row {row}: not declared"));
            assert_eq!(d.placement_ports, [ids], "{name}, row {row}");
            let shown = d.contract.inputs[usize::try_from(ids).expect("an input")]
                .view
                .cells
                .iter()
                .map(|c| c.buffer.0);
            let shown: BTreeSet<&str> = shown
                .map(|b| d.buffers[usize::try_from(b).expect("a role")].name)
                .collect();
            assert!(
                shown.len() == 1 && shown.iter().all(|n| n.ends_with("ids")),
                "{name}, row {row}: {shown:?}"
            );
        }
        assert_eq!(
            declared(rows, &[2048, 32]),
            None,
            "{name}: it has no more rows"
        );
    }
}

/// **The card's table has each kernel that sorts the rows with the input that it names**, at each
/// of its rows, which is what startup asks: with none a plan would run it as one that keeps its
/// rows in their places.
#[test]
fn the_table_has_each_kernel_that_sorts_with_its_input() {
    use coral_kernel_h100::declared::{declared, KERNELS};
    for (name, rows) in sorting(2048) {
        assert!(named(name).is_some(), "{name} names no input");
        assert!(KERNELS.iter().any(|k| k.text.name == name), "{name}");
        for row in 0..rows.len() as u64 {
            let places = declared(name, row, &[2048, 32]).map(|d| d.placement_ports);
            assert_eq!(places, named(name), "{name}, row {row}");
        }
    }
}
