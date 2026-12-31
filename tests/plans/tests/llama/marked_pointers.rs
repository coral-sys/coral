//! **What the kernels' builds say of their arguments, over the real Llama 3.1 8B plans** and the
//! committed manifests: every plan passes the check that the MI210's target asks before a GPU opens
//! (`check_marked_pointers`), and the farthest that each marked pointer has to its buffer's end is
//! printed. The rule's own controls: `plan/devices/tests/marked_pointers.rs`; the target's call of
//! it: `tests/fake-driver/tests/marked_pointers.rs`.
use crate::plans;
use coral_kernel_mi210::launch_digests::LAUNCH_DIGESTS;
use coral_plan_ir::data::{ArgData, DeploymentData, LaunchData, PlanData};
use coral_plan_analysis::inside::find_bytes_to_buffer_end;
use coral_plan_devices::marked_pointers::{
    check_marked_pointers, CodeRequirements, ArgumentRefusal, CAUSE_NOT_LISTED,
    MAX_32_BIT_OFFSET_BYTES,
};
use coral_plan_schema::binary::RANGE32_BYTES;
use coral_plan_devices::slot_asks::{ArgumentRequirement, ArgumentKind};
use std::collections::BTreeMap;
use std::time::Instant;

const KERNELS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../std/kernels/mi210/kernels"
);

/// A pointer that a build keeps in 32 bits.
pub(crate) const NEAR: ArgumentKind = ArgumentKind::Pointer { near: true };

/// The kind of the words of a `param` line without its name and number; `None` for a parameter that
/// no one argument fills.
fn kind(words: &str) -> Option<ArgumentKind> {
    match words {
        "ptr" => Some(ArgumentKind::Pointer { near: false }),
        "ptr range32" => Some(NEAR),
        "null" => Some(ArgumentKind::Unused),
        "i64" | "u64" => Some(ArgumentKind::Number { width: 8 }),
        "i32" | "u32" | "f32" => Some(ArgumentKind::Number { width: 4 }),
        _ => None,
    }
}

/// The block that a manifest names: `64x16x1`, and the numbers that it leaves out are 1.
fn block(manifest: &str) -> [u32; 3] {
    let line = manifest
        .lines()
        .find_map(|l| l.strip_prefix("block "))
        .expect("a block");
    let mut of = line.split('x').map(|n| n.parse().expect("a number"));
    std::array::from_fn(|_| of.next().unwrap_or(1))
}

/// Every kernel and pick of the catalog under its launch digest, a kernel with what the `param`
/// lines of its manifest say of each slot: its kind, with the hint of a pointer, and its number. A
/// pick's manifest lies in another directory. A collective of the catalog is neither, and no entry
/// here.
pub(crate) fn codes() -> Vec<CodeRequirements> {
    let one = |(entry, hex): &(&str, &str)| {
        let mut digest = [0; 32];
        for (i, b) in digest.iter_mut().enumerate() {
            *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("a digest in hex");
        }
        let text =
            std::fs::read_to_string(format!("{KERNELS}/gfx90a/manifests/{entry}.manifest")).ok();
        let lines = |t: &String| -> Vec<(String, u64)> {
            let lines = t
                .lines()
                .filter_map(|l| l.strip_prefix("param "))
                .map(|l| l.split(' ').collect::<Vec<_>>());
            lines
                .map(|w| {
                    (
                        [&w[1..2], &w[3..]].concat().join(" "),
                        w[2].parse().expect("a number"),
                    )
                })
                .collect()
        };
        // A product has the six words of its launch, and hipBLASLt asks no number of them.
        let six = || {
            ["ptr", "ptr", "ptr", "i32", "ptr", "i64"]
                .map(|k| (k.to_string(), 1))
                .to_vec()
        };
        let said = text.as_ref().map_or_else(six, lines);
        let slot = |(words, multiple): &(String, u64)| {
            kind(words).map(|kind| ArgumentRequirement {
                kind,
                multiple_of: *multiple,
            })
        };
        let pick = std::path::Path::new(&format!("{KERNELS}/hipblaslt/manifests/{entry}.manifest"))
            .exists();
        (text.is_some() || pick).then(|| CodeRequirements {
            digest,
            name: entry.to_string(),
            slots: said.iter().filter_map(slot).collect(),
            boxes: vec![],
            first_unknown_param: said.iter().position(|w| slot(w).is_none()),
            shared_memory_need: None,
            cluster: [1; 3],
            block: text.as_ref().map_or([1; 3], |t| block(t)),
        })
    };
    LAUNCH_DIGESTS.iter().filter_map(one).collect()
}

/// The limit that this check asks and the one that the plain contract code refuses a buffer by at
/// compile time are one number. Checked code cannot take it from there, so this test holds the two
/// together.
#[test]
fn startup_and_the_contracts_have_one_limit() {
    assert_eq!(usize::try_from(MAX_32_BIT_OFFSET_BYTES), Ok(RANGE32_BYTES));
}

pub(crate) fn check(d: &DeploymentData, codes: &[CodeRequirements]) -> Result<(), ArgumentRefusal> {
    check_marked_pointers(d, codes, &mut 0)
}

/// The launches of `p`, unit by unit.
fn launches<'a>(d: &'a DeploymentData, p: &'a PlanData) -> impl Iterator<Item = &'a LaunchData> {
    let contracts = p.units.iter().map(|u| &d.contracts[u.contract.0 as usize]);
    contracts.flat_map(|c| &c.events).flat_map(|e| &e.launches)
}

/// **No plan is refused**, on one GPU and on two. The table: for each kernel and marked slot, the
/// most bytes from the pointer to its buffer's end over the plans that launch it.
#[test]
fn every_plan_passes_and_the_farthest_marked_pointers_are_told() -> Result<(), String> {
    let codes = codes();
    let by_digest: BTreeMap<&[u8], &CodeRequirements> =
        codes.iter().map(|c| (&c.digest[..], c)).collect();
    for gpus in [1, 2] {
        let d = &plans(gpus)?.deployment;
        let from = Instant::now();
        assert_eq!(check(d, &codes), Ok(()), "{gpus} GPU(s)");
        let ms = from.elapsed().as_secs_f64() * 1e3;
        let mut far: BTreeMap<(&str, usize), i64> = BTreeMap::new();
        let (mut kernels, mut library, mut others, mut nulls) = (0, 0, 0, 0);
        for p in &d.plans {
            for l in launches(d, p) {
                let Some(c) = by_digest.get(&l.digest[..]) else {
                    others += 1;
                    continue;
                };
                if c.name.starts_with("lt_") {
                    library += 1;
                    continue;
                }
                kernels += 1;
                for (s, a) in l
                    .args
                    .iter()
                    .enumerate()
                    .filter(|(s, _)| c.slots[*s].kind == NEAR)
                {
                    let ArgData::Ptr { buffer, offset } = a else {
                        nulls += 1;
                        continue;
                    };
                    let n = find_bytes_to_buffer_end(&p.frame, buffer.0, &offset.linear, &mut 0)
                        .ok_or("no number")?;
                    let most = far.entry((c.name.as_str(), s)).or_default();
                    *most = n.max(*most);
                }
            }
        }
        println!(
            "{gpus} GPU(s), {} plans: launches of kernels {kernels}, of the library {library}, copies, collectives and \
             host work {others}; {nulls} marked slots given NULL; checked in {ms:.1} ms",
            d.plans.len()
        );
        for ((kernel, slot), n) in &far {
            println!("| {gpus} | {kernel} | {slot} | {n} |");
        }
        assert!(
            !far.is_empty() && library > 0 && far.values().all(|n| *n <= MAX_32_BIT_OFFSET_BYTES)
        );
    }
    Ok(())
}

/// Control on the real plans: a launched kernel whose manifest is not there is refused. A pool with
/// a page too many: `page_limit.rs`.
#[test]
fn a_missing_manifest_is_refused() -> Result<(), String> {
    let codes = codes();
    for gpus in [1, 2] {
        let d = &plans(gpus)?.deployment;
        let mut all = d.plans.iter().flat_map(|p| launches(d, p));
        let first = all.find_map(|l| {
            codes
                .iter()
                .position(|c| !c.name.starts_with("lt_") && c.digest[..] == l.digest[..])
        });
        // Two kernels may be one code object: every entry of its digest goes.
        let gone = codes[first.ok_or("no plan launches a kernel")?].digest;
        let fewer: Vec<_> = codes.iter().filter(|c| c.digest != gone).cloned().collect();
        assert_eq!(
            check(d, &fewer).map_err(|r| (r.cause, r.code)),
            Err((CAUSE_NOT_LISTED, None))
        );
    }
    Ok(())
}
