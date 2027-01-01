//! **What a start asks of a contract of the mesh beside a plan**: that each cell it masks is one
//! that it reads, and that the rows it reads are shown (`coral_plan_devices::declared`), by the
//! proved checks that the start runs, for every kernel and row of the table at three step sizes.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_kernel_tpu::declared::{all_codes, declared, KERNELS};
use coral_plan_devices::declared::{check_masked_read, check_rows_shown};
use coral_plan_kernel_declarations::kernel_of;
use coral_plan_schema::declared::{CardKernel, DeclaredWire};
use std::collections::BTreeSet;

/// The sizes of a kernel whose most are `most`, in a step of `rows` rows: of 32 requests and of the
/// most, and with the pages that some program is built for, the table's own most among them. A head
/// has the requests alone, or in front of the rows that it picks from: 32 or 64, or the most.
fn sizes(most: &[i64], rows: i64) -> Vec<Vec<i64>> {
    let mut all = match *most {
        [last] => vec![vec![rows], vec![last]],
        [first, last] => {
            let of = [32, 64, first, last].into_iter();
            of.flat_map(|n| [vec![rows, n], vec![n, rows]]).collect()
        }
        [_, last, pages] => {
            let of = [32, last].into_iter();
            of.flat_map(|n| [1024, 2048, pages].map(|p| vec![rows, n, p]))
                .collect()
        }
        // Two stores, each with pages of its own.
        [_, last, pages, others] => vec![
            vec![rows, 32, pages, others],
            vec![rows, last, pages, others],
        ],
        _ => panic!("sizes of another kind: {most:?}"),
    };
    all.sort_unstable();
    all.dedup();
    all
}

/// Every row of every kernel that there is at these sizes.
fn all(rows: i64) -> Vec<(String, DeclaredWire)> {
    let mut all = vec![];
    for k in KERNELS {
        for args in sizes(k.most, rows) {
            for row in 0..32 {
                let d = declared(k.text.name, row, &args);
                all.extend(d.map(|d| (format!("{} {row} {args:?}", k.text.name), d)));
            }
        }
    }
    all
}

/// Whether `program` is the one that `build` names, captured at these sizes or at others: the names
/// are alike word by word, but for the numbers that are a size.
fn at_some_size(build: &str, args: &[i64], program: &str) -> bool {
    let cut = |w: &str| {
        let letters = w.trim_end_matches(|c: char| c.is_ascii_digit());
        (letters.to_string(), w[letters.len()..].to_string())
    };
    let of_size = |n: &str| n.parse().is_ok_and(|n: i64| args.contains(&n));
    build.split('_').count() == program.split('_').count()
        && build.split('_').zip(program.split('_')).all(|(b, p)| {
            let ((b, n), (p, m)) = (cut(b), cut(p));
            b == p && (n == m || of_size(&n))
        })
}

/// Whether the kernel has a program, at whatever size. One without any cannot be launched by a
/// start, and no size of it is asked. A kernel that no size above makes a text of counts as one
/// that has a program, so that it is missed.
fn has_a_program(k: &CardKernel) -> bool {
    let texts: Vec<(Vec<i64>, Vec<String>)> = [32, 512, 1_024]
        .into_iter()
        .flat_map(|rows| sizes(k.most, rows))
        .flat_map(|args| (0..32).map(move |row| (row, args.clone())))
        .filter_map(|(row, args)| {
            let text = (k.text.declared)(row, &args)?;
            Some((args, text.builds.iter().map(ToString::to_string).collect()))
        })
        .collect();
    texts.is_empty()
        || texts.iter().any(|(args, builds)| {
            builds
                .iter()
                .all(|b| all_codes().any(|(name, _)| at_some_size(b, args, name)))
        })
}

#[test]
fn a_program_is_known_at_another_size() {
    let build = "all8_experts_fp8_e256_r32_bf16";
    assert!(at_some_size(
        build,
        &[32],
        "all8_experts_fp8_e256_r1024_bf16"
    ));
    assert!(at_some_size(build, &[32], build));
    for other in [
        "all8_experts_fp4_e256_r1024_bf16",
        "all8_experts_fp8_e128_r32_bf16",
        "all8_experts_fp8_e256_n32_r32_bf16",
        "all8_gates_fp8_e256_r32_bf16",
    ] {
        assert!(!at_some_size(build, &[32], other), "{other}");
    }
}

#[test]
fn a_start_takes_what_each_kernel_masks_and_shows() {
    let mut seen = BTreeSet::new();
    for (name, d) in [32, 512, 1_024].into_iter().flat_map(all) {
        let kernel = name.split(' ').next().expect("a name").to_string();
        let k = kernel_of(d).unwrap_or_else(|| panic!("{name}: no kernel"));
        assert!(check_masked_read(&k), "{name}: masks what it does not read");
        assert!(check_rows_shown(&k), "{name}: rows that nothing shows");
        println!("{name}: {} masks", k.masked.len());
        seen.insert(kernel);
    }
    // A head is made for some of the step sizes alone.
    let (here, without): (Vec<_>, Vec<_>) = KERNELS.iter().partition(|k| has_a_program(k));
    let without: Vec<_> = without.iter().map(|k| k.text.name).collect();
    println!(
        "ASKED {} kernels; {} without a program: {without:?}",
        seen.len(),
        without.len()
    );
    let missed = |seen: &BTreeSet<String>| -> Vec<&str> {
        let all = here.iter().map(|k| k.text.name);
        all.filter(|name| !seen.contains(*name)).collect()
    };
    assert_eq!(missed(&seen), [""; 0]);
    assert_eq!(seen.len() + without.len(), KERNELS.len(), "{without:?}");
    assert!(
        seen.len() > without.len(),
        "most of the table has no program"
    );
    // Planted: a kernel that has a program and was not asked.
    for kernel in &seen {
        let mut fewer = seen.clone();
        fewer.remove(kernel);
        assert_eq!(missed(&fewer), [kernel.as_str()]);
    }
}

/// An attention over latents says of each rank's pool what counts for nothing there: the one that
/// has the whole pool on each chip, and the one that DeepSeek-V2-Lite's server runs, of an eighth a
/// chip. (The attentions over two stores mask nothing.) Planted: one of these masks a byte beside
/// what is read.
#[test]
fn a_mask_beside_what_is_read_is_refused() {
    let all = all(512);
    for kernel in ["all_attend_latent", "dealt_attend"] {
        let of = all
            .iter()
            .find(|(name, _)| name.split(' ').next() == Some(kernel));
        let (name, of) = of.unwrap_or_else(|| panic!("{kernel} at no size"));
        assert!(!of.masked.is_empty(), "{name}: nothing is masked");
        for at in [0, of.masked.len() / 2, of.masked.len() - 1] {
            let mut d = of.clone();
            d.masked[at].cells[0].offset.linear.constant += 1;
            let k = kernel_of(d).expect("a kernel");
            assert!(!check_masked_read(&k), "{name}: mask {at}");
        }
    }
}
