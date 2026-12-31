//! The generated lists of the library's builds.
use coral_kernel_mi210::binaries::matmul;
use coral_kernel_mi210::declared::table_digest_of;
use coral_kernel_mi210::picks::LISTS;
use coral_plan_schema::binary::{constant, Binary};

/// The products of a layer on each of two GPUs.
const TWO_GPUS: [&str; 4] = [
    "LT_L31_TP2_DOWN",
    "LT_L31_TP2_GATE_UP",
    "LT_L31_TP2_O",
    "LT_L31_TP2_QKV",
];

/// Every build of the table is in one list. On two GPUs each prompt class from 256 rows on is
/// served by the library's own answer for that many rows, never by the one for a larger class: the
/// first build that holds the class ends at it.
#[test]
fn each_prompt_class_of_two_gpus_has_a_build_of_its_own() {
    assert_eq!(
        LISTS.iter().map(|l| l.1.len()).sum::<usize>(),
        matmul::ALL.len()
    );
    for name in TWO_GPUS {
        let list = LISTS.iter().find(|l| l.0 == name).expect("a list").1;
        for rows in [256, 384, 512, 768, 1024, 1536, 2048, 2432, 4864] {
            let own = format!("{}_m{rows}_8c4e3458", name.to_lowercase());
            let first = |list: &[&'static Binary]| {
                list.iter()
                    .find(|b| rows <= constant(b, "ROWS_HI"))
                    .map(|b| b.entry.to_string())
            };
            assert_eq!(first(list), Some(own.clone()));
            // Control: without that build the class falls to a larger one's, and the largest class
            // to none.
            let without: Vec<_> = list.iter().copied().filter(|b| b.entry != own).collect();
            assert_eq!(
                first(&without).is_some_and(|e| e != own),
                rows < 4864,
                "{own}"
            );
        }
    }
}

/// The rows that a build takes: more than the first number, up to the second.
type Rows = (usize, usize);

/// The pairs of builds of one digest, and among them those that take a number of rows in common.
fn of_one_digest(all: &[(&'static str, [u8; 32], Rows)]) -> (usize, Vec<[&'static str; 2]>) {
    let (mut pairs, mut both) = (0, vec![]);
    for (i, (a, digest, (lo, hi))) in all.iter().enumerate() {
        for (b, _, (from, to)) in all[..i].iter().filter(|(_, d, _)| d == digest) {
            pairs += 1;
            if from < hi && lo < to {
                both.push([*b, *a]);
            }
        }
    }
    (pairs, both)
}

/// **A launch finds one build.** A digest names the library's algorithm and not the rows, and a
/// device has every build of the folder loaded: among the builds of one digest it takes the first
/// whose rows hold the launch's. So no two of them have a number of rows in common.
#[test]
fn builds_of_one_digest_share_no_row_count() {
    let rows = |b: &Binary| (constant(b, "ROWS_LO"), constant(b, "ROWS_HI"));
    let digest = |b: &Binary| table_digest_of(b.entry).expect("a launch digest");
    let mut all: Vec<_> = matmul::ALL
        .iter()
        .map(|b| (b.entry, digest(b), rows(b)))
        .collect();
    let (pairs, both) = of_one_digest(&all);
    assert!(pairs > 100, "{pairs} pairs of one digest");
    assert_eq!(both, Vec::<[&str; 2]>::new());
    // Planted: a build of the first one's digest that takes its last number of rows too.
    let (first, digest, (_, hi)) = all[0];
    all.push(("another", digest, (hi - 1, hi + 1)));
    assert!(of_one_digest(&all).1.contains(&[first, "another"]));
}
