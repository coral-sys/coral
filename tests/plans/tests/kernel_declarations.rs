//! What startup is handed for each kernel of a card.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_kernel_declarations::kernel_of;
use coral_device_h100::H100Kernels;
use coral_device_mi210::Mi210Kernels;
use coral_plan_ir::plugin::kernels::KernelDeclarations;
use coral_plan_schema::declared::{CardKernel, DeclaredWire};

type Asked = fn(&str, u64, &[i64]) -> Option<DeclaredWire>;

/// A card's name, its table, its own function, and whether startup is handed a kernel.
type Card = (
    &'static str,
    Vec<(&'static str, &'static [i64])>,
    Asked,
    fn(&str, u64, &[i64]) -> bool,
);

/// The kernels of a card's table, each with the most of its sizes.
fn listed(all: &[CardKernel]) -> Vec<(&'static str, &'static [i64])> {
    all.iter().map(|k| (k.text.name, k.most)).collect()
}

fn cards() -> [Card; 2] {
    [
        (
            "H100",
            listed(coral_kernel_h100::declared::KERNELS),
            coral_kernel_h100::declared::declared,
            |n, r, a| H100Kernels::declared(n, r, a).is_some(),
        ),
        (
            "MI210",
            listed(coral_kernel_mi210::declared::KERNELS),
            coral_kernel_mi210::declared::declared,
            |n, r, a| Mi210Kernels::declared(n, r, a).is_some(),
        ),
    ]
}

/// Sizes that many kernels take: `n` for the first size and at most 32 of `n` for each other one,
/// none above the kernel's largest.
fn sizes(most: &[i64], n: i64) -> Vec<i64> {
    most.iter()
        .enumerate()
        .map(|(at, most)| if at == 0 { n } else { n.min(32) }.min(*most))
        .collect()
}

#[test]
fn a_wrong_name_row_or_size_has_no_answer() {
    assert_eq!(
        [H100Kernels::target(), Mi210Kernels::target()],
        ["cuda:sm_90", "hip:gfx90a"]
    );
    assert!(H100Kernels::declared("folded_sorted_experts", 0, &[2048, 32]).is_some());
    for (name, row, args) in [
        ("folded_sorted_expert", 0, &[2048, 32][..]),
        ("", 0, &[2048, 32]),
        ("folded_sorted_experts", 4, &[2048, 32]),
        ("folded_sorted_experts", u64::MAX, &[2048, 32]),
        ("folded_sorted_experts", 0, &[2048]),
        ("folded_sorted_experts", 0, &[2048, 32, 1]),
        ("folded_sorted_experts", 0, &[-1, 32]),
        ("folded_sorted_experts", 0, &[i64::MAX, 32]),
    ] {
        assert!(
            H100Kernels::declared(name, row, args).is_none(),
            "{name}, row {row}, {args:?}"
        );
    }
    assert!(
        Mi210Kernels::declared("folded_sorted_experts", 0, &[2048, 32]).is_none(),
        "the other card's kernel"
    );
}

/// A kernel is looked for by its name, so no two of a card have one name; they stand sorted.
#[test]
fn no_two_kernels_of_a_card_have_one_name() {
    for (card, table, ..) in cards() {
        for two in table.windows(2) {
            assert!(two[0].0 < two[1].0, "{card}: {} and {}", two[0].0, two[1].0);
        }
    }
}

/// **Every kernel of both cards is handed over as its text has it**: at the first sizes that its
/// first row takes, it has an answer unless a parameter of it has no range, and those are told by
/// name.
#[test]
fn every_kernel_of_a_card_is_handed_over() {
    for (card, table, asked, handed) in cards() {
        let (mut all, mut without) = (0, vec![]);
        for (name, most) in &table {
            let found = [2048, 512, 64, 32, 8, 1].into_iter().find_map(|n| {
                let args = sizes(most, n);
                Some((asked(name, 0, &args)?, args))
            });
            let Some((x, args)) = found else {
                without.push(format!("{name}: its first row takes none of these sizes"));
                continue;
            };
            let unbounded: Vec<&str> = x
                .params
                .iter()
                .filter(|p| p.range.is_none())
                .map(|p| p.name)
                .collect();
            assert_eq!(
                handed(name, 0, &args),
                unbounded.is_empty(),
                "{card}, {name}"
            );
            if !unbounded.is_empty() {
                without.push(format!("{name}: {unbounded:?} has no range"));
                continue;
            }
            all += 1;
            let k = kernel_of(x.clone()).expect("handed over");
            assert_eq!(
                (k.ops.len(), k.codecs.len(), k.params.len()),
                (x.ops.len(), x.codecs.len(), x.params.len())
            );
            assert_eq!(
                (k.roles.len(), k.places),
                (x.buffers.len(), x.placement_ports),
                "{card}, {name}"
            );
            assert_eq!(
                k.contract.events.len(),
                x.contract.events.len(),
                "{card}, {name}"
            );
            for (r, own) in k.roles.iter().zip(&x.buffers) {
                assert!(
                    r.align.is_power_of_two() && r.align <= 8,
                    "{card}, {name}, {}: {}",
                    own.name,
                    r.align
                );
                assert_eq!(
                    r.bytes,
                    own.bytes.filter(|_| own.requests == 0),
                    "{card}, {name}, {}",
                    own.name
                );
            }
        }
        println!(
            "{card}: {all} of {} kernels are handed over; {without:#?}",
            table.len()
        );
        assert!(all > 0, "{card}");
    }
}

#[test]
fn a_parameter_that_nothing_bounds_has_no_answer() {
    let mut x = coral_kernel_h100::declared::declared("folded_sorted_experts", 0, &[2048, 32])
        .expect("a declaration");
    assert!(kernel_of(x.clone()).is_some());
    x.params[0].range = None;
    assert!(kernel_of(x).is_none());
}

/// **A launch is on the device of its rank**, by the declaration's own numbers: a kernel of one
/// rank has 0 alone, and a join of two cards has both.
#[test]
fn each_launch_is_on_the_device_of_its_rank() {
    let mut joins = 0;
    for (card, table, asked, _) in cards() {
        for (name, most) in &table {
            let found = [2048, 512, 64, 32, 8, 1]
                .into_iter()
                .find_map(|n| asked(name, 0, &sizes(most, n)));
            let Some(k) = found.and_then(kernel_of) else {
                continue;
            };
            let launches: Vec<_> = k.contract.events.iter().flat_map(|e| &e.launches).collect();
            assert!(
                launches.iter().all(|l| l.device == l.rank),
                "{card}, {name}"
            );
            joins += usize::from(launches.iter().any(|l| l.rank == 1));
        }
    }
    assert!(
        joins >= 2,
        "{joins} kernels over two cards, one a card at the least"
    );
}

/// A text that names a device itself has no declaration: it is not turned into another in silence.
#[test]
fn a_text_that_names_a_device_is_refused() {
    let x = coral_kernel_mi210::declared::declared("sum_join", 0, &[64])
        .expect("the join of two cards");
    assert!(kernel_of(x.clone()).is_some());
    let mut named = x;
    named.contract.events[0].launches[0].device = 1;
    assert!(kernel_of(named).is_none());
}
