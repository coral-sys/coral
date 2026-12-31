//! A weight of FP8 codes and scales has one form in every plan: the codes from byte 0 of its buffer
//! on, and the scales after the last code up to the buffer's end.
use super::*;
use coral_runtime_runner::loader::entry_pairs::whole_pairs;
use coral_kernel_h100::launch_digests::LAUNCH_DIGESTS;
use coral_plan_ir::data::PlanData;
use coral_plan_ir::ids::BufferIx;

/// The weights in codes and scales by the rows and columns of each, with how many layers have one.
/// The drafter's one layer is of the kind with attention: it adds one to each count but the
/// recurrent layers' (the third).
const WEIGHTS: [([i64; 2], usize); 6] = [
    ([2048, 4096], 40 + 1),
    ([9216, 2048], 10 + 1),
    ([12288, 2048], RECURRENT),
    // The downs of the 256 experts and of the shared one after them, and their gates and ups.
    ([257 * 2048, 512], 40 + 1),
    ([257 * 1024, 2048], 40 + 1),
    // The drafter's own copy of the output matrix.
    ([248_320, 2048], 1),
];

/// The bytes of buffer `b`, whose tiles have fixed sizes.
fn bytes(p: &PlanData, b: BufferIx) -> i64 {
    let of = &p.frame.buffers[b.0 as usize];
    let tiles = &p.frame.allocs[of.alloc as usize].tiles;
    tiles
        .iter()
        .skip(of.first as usize)
        .take(of.count as usize)
        .map(|t| t.constant)
        .sum()
}

/// Every fact of a plan about such a weight, at its start and at its end, has the one form, and the
/// plans speak of all of them.
#[test]
fn the_scales_of_every_weight_lie_after_its_codes() -> Result<(), String> {
    let (p, _) = built()?;
    let (mut found, mut wrong) = (BTreeMap::<u64, [i64; 2]>::new(), vec![]);
    for (q, plan) in p.deployment.plans.iter().enumerate() {
        for fact in plan.entry.iter().chain(&plan.exit) {
            let AssertData::Stores { view, target } = fact else {
                continue;
            };
            let ([code, scale], -1) = (&view.cells[..], target.group.linear.constant) else {
                continue;
            };
            let b: Vec<i64> = view.bounds.iter().map(|x| x.constant).collect();
            let node = target.node.base.0;
            assert_eq!(b.len(), 9, "plan {q}, weight {node}");
            let form = (
                code.buffer == scale.buffer,
                code.offset.linear.constant,
                scale.offset.linear.constant,
            );
            if form != (true, 0, b[2]) || bytes(plan, code.buffer) != b[2] + 4 * b[5] * b[7] {
                wrong.push(format!("plan {q}, weight {node} {b:?}: {form:?}"));
            }
            found.insert(node, [b[3], b[4]]);
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong: {:#?}",
        wrong.len(),
        &wrong[..wrong.len().min(8)]
    );
    let mut kinds = BTreeMap::<[i64; 2], usize>::new();
    found
        .values()
        .for_each(|k| *kinds.entry(*k).or_default() += 1);
    assert_eq!(kinds, BTreeMap::from(WEIGHTS));
    Ok(())
}

/// **The load plan names each of them as a server's start takes it** (`whole_pairs`), the drafter's
/// five among them.
#[test]
fn a_start_takes_every_fact_of_the_load_plan() -> Result<(), String> {
    let (p, _) = built()?;
    let load = &p.deployment.plans[find_plan(p, |r| *r == PlanRole::Load)];
    let mut weights = 0;
    for fact in &load.entry {
        let AssertData::Stores { view, target } = fact else {
            continue;
        };
        let [_, scale] = &view.cells[..] else {
            continue;
        };
        let node = target.node.base.0;
        let l = whole_pairs(fact, vec![])
            .ok_or_else(|| format!("weight {node} is not in the one form"))?;
        let s = l.scales.as_ref().ok_or("no scales")?;
        assert_eq!(
            (l.buffer, l.width, l.key),
            (scale.buffer.0, 1, (-1, 0)),
            "weight {node}"
        );
        assert_eq!((s.start, s.width), (l.count, 4), "weight {node}");
        weights += 1;
    }
    assert_eq!(weights, WEIGHTS.iter().map(|(_, n)| n).sum::<usize>());
    Ok(())
}

/// What a kind of product is called here, and which kernels are of it.
type Kind = (&'static str, fn(&str) -> bool);

/// **Each pass runs the 8-bit builds for the drafter's five weights of codes and scales**, by the
/// digests of what it launches: a plan that only proposes names no value, so its contracts say
/// nothing of a weight. Of the 16-bit products a pass runs `mtp.fc` alone, which the checkpoint
/// keeps in 16 bits. **No step of the model runs the head in 8 bits**, and each runs the one in 16.
#[test]
fn every_pass_runs_the_builds_for_eight_bits() -> Result<(), String> {
    let (p, _) = built()?;
    let named: BTreeMap<&str, &str> = LAUNCH_DIGESTS
        .iter()
        .map(|(name, digest)| (*digest, *name))
        .collect();
    let kinds: [Kind; 9] = [
        ("queries, keys and values", |n| {
            n.starts_with("dg") && n.contains("_n9216_k2048_")
        }),
        ("the attention's end", |n| {
            n.starts_with("dg") && n.contains("_n2048_k4096_")
        }),
        // vLLM's two, and this project's in a step of 8,192 rows and more.
        ("the experts' two", |n| {
            ["q36_fp8_", "experts_up_fp8_", "experts_down_fp8_"]
                .iter()
                .any(|x| n.starts_with(x))
        }),
        ("mtp.fc", |n| n.starts_with("lt_q36_out_")),
        ("16-bit queries", |n| n.starts_with("lt_q36_qkv")),
        ("the head", |n| {
            n.starts_with("dg") && n.contains("_n248320_k2048_")
        }),
        ("the head in 16 bits", |n| {
            n.starts_with("lt_q36") && n.contains("_head_")
        }),
        ("the vendor library's", |n| n.starts_with("lt_")),
        ("keys and values stored", |n| {
            n.starts_with("vllm_kv_write_flash")
        }),
    ];
    let (mut found, mut heads) = (vec![], vec![]);
    for (plan, out) in p.deployment.plans.iter().zip(&p.plans) {
        let events = plan
            .units
            .iter()
            .flat_map(|u| &p.deployment.contracts[u.contract.0 as usize].events);
        let hex = |d: &[u8]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let ran: Vec<&str> = events
            .flat_map(|e| &e.launches)
            .filter_map(|l| named.get(&hex(&l.digest)[..]).copied())
            .collect();
        let counts = kinds.map(|(_, is)| ran.iter().filter(|n| is(n)).count());
        let PlanRole::Proposes { passes, .. } = &out.role else {
            if matches!(out.role, PlanRole::Serving(_)) {
                heads.push((counts[5], counts[6]));
            }
            continue;
        };
        println!(
            "STATES {} passes: {:?}",
            passes.len(),
            kinds
                .map(|(what, _)| what)
                .iter()
                .zip(counts)
                .collect::<Vec<_>>()
        );
        found.push((passes.len(), counts));
    }
    // A pass that only keeps has the product for the keys and values and the one before the layer,
    // and nothing behind the keys and values. The pass behind it reads those of its row and stores
    // none, else that row would not count for a later step. Of the vendor's library each pass has
    // `mtp.fc`, and a whole one the router.
    let of_each = |(class, passes): (BatchBucketWire, u64)| {
        let n = passes as usize;
        let whole = n - usize::from(keeps_first(class));
        let stored = n - usize::from(keeps_first(class) && n > 1);
        (n, [n, whole, 2 * whole, n, 0, whole, 0, n + whole, stored])
    };
    assert_eq!(found, passes_after().map(of_each).collect::<Vec<_>>());
    assert_eq!(
        heads,
        vec![(0, 1); CLASSES.len()],
        "the heads of the model's own steps"
    );
    Ok(())
}
