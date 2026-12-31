//! Planted: a wrong kernel or a wrong pool in the plans of two layers, one with a window and one
//! without. Each is refused by name.
//!
//! What no plan check sees: a windowed kernel under the operator's words of a layer without a
//! window, or the other way round. A launch names its code by a digest alone, so `verify_plan`
//! accepts such a plan. A run on a card has to tell the two apart by value: a test of a windowed
//! layer needs rows with real weight before the window.
use super::refusal_of;
use coral_gemma3_mi210::kernels;
use coral_test_plans::llama::catalog;
use coral_kernel_mi210::pools::MOST_PAGES;
use coral_test_plans::contracts::runs_kernel;
use coral_model_gemma3::graph::gemma_ops::ATTENTION_SCALED;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_analysis::int_args::CAUSE_NOT_ARGS_FACT;
use coral_plan_units::unit::{GRAPH, LENGTHS};
use coral_plan_dataflow::values_src::CAUSE_WRITER_BETWEEN;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_test_plans::gemma3_27b::{plans_of, two_layers, PAGES};
use std::collections::{BTreeMap, BTreeSet};

/// What refused a plan: the rule, its cause, and the ids of the operators that the refused unit
/// computes.
type Refused = (Rule, &'static str, Vec<String>);

/// What refuses two layers from `catalog`. `None`: nothing does.
fn two_layers_from(
    catalog: &KernelCatalogWire,
    pages: [u64; 2],
) -> Result<Option<Refused>, String> {
    let text = two_layers()?;
    let d = plans_of(&text, catalog, pages)?.deployment;
    let Some(why) = refusal_of(&text, &d)? else {
        return Ok(None);
    };
    let Refusal::Failed {
        rule, cause, site, ..
    } = &why
    else {
        return Err(format!("{why:?}"));
    };
    let (Some(plan), Some(unit)) = (site.plan, site.unit) else {
        return Err(format!("no unit: {why:?}"));
    };
    let of = &d.contracts[d.plans[plan as usize].units[unit.0 as usize].contract.0 as usize];
    let ids = of
        .body
        .iter()
        .map(|b| d.policy.ops[b.op as usize].id.clone())
        .collect();
    Ok(Some((*rule, cause, ids)))
}

/// The kernels with the build of entry `of` of `wrong` in the place of that of `right`, which keeps
/// what it covers.
fn with_build(
    right: &str,
    wrong: &KernelCatalogWire,
    of: &str,
) -> Result<KernelCatalogWire, String> {
    let mut c = kernels::text();
    let id = |x: &str| format!("coral.mi210/{x}");
    let build = wrong
        .by_id(&id(of))
        .ok_or_else(|| format!("no {of}"))?
        .build;
    c.entries
        .iter_mut()
        .find(|e| e.id == id(right))
        .ok_or_else(|| format!("no {right}"))?
        .build = build;
    Ok(c)
}

/// The words of a card's half of the attention: a layer that sees all positions, and one that sees
/// the last 1,024.
const WHOLE: [u64; 9] = [1, 16, 8, 128, 1, 0, 0, 0, 168];
const WINDOWED: [u64; 9] = [1, 16, 8, 128, 2, 1024, 0, 0, 168];

/// Each kind of layer without its own kernels, at one row and at a prompt: the other kind's do not
/// stand in, since the operator's words name the window.
#[test]
fn no_layer_takes_the_attention_kernel_of_the_other_kind() -> Result<(), String> {
    let text = two_layers()?;
    for (missing, words) in [
        ("vua_decode_bf16_qh16_g2_d128_p16_s16", WHOLE),
        ("vua_decode_bf16_qh16_g2_d128_p16_s64", WHOLE),
        ("prompts_parted", WHOLE),
        ("vua_decode_bf16_qh16_g2_d128_p16_s16_w1024_r32", WINDOWED),
        ("uattn_bf16_qh16_kvh8_d128_p16_w1024_r32", WINDOWED),
        ("uattn_bf16_qh16_kvh8_d128_p16_w1024_r32_m128", WINDOWED),
    ] {
        let mut c = kernels::text();
        let id = format!("coral.mi210/{missing}");
        let before = c.entries.len();
        c.entries.retain(|e| e.id != id);
        assert_eq!(c.entries.len(), before - 1, "{id}");
        let why = plans_of(&text, &c, PAGES)
            .err()
            .ok_or_else(|| format!("{id}: a plan without it"))?;
        let named = format!("op: \"{}\", words: {words:?}", ATTENTION_SCALED);
        assert!(
            why.contains("Uncovered") && why.contains(&named),
            "{id}: {why}"
        );
    }
    Ok(())
}

/// The plans with every attention of one kind of layer said to compute the other kind's.
#[test]
fn an_attention_that_computes_the_other_kind_is_refused() -> Result<(), String> {
    let text = two_layers()?;
    let good = plans_of(&text, &kernels::text(), PAGES)?.deployment;
    let row = |words: [u64; 9]| {
        let at = good
            .policy
            .ops
            .iter()
            .position(|r| r.id == ATTENTION_SCALED && r.attributes == words);
        at.map(|n| n as u64)
            .ok_or_else(|| format!("no operator {words:?}"))
    };
    let (whole, windowed) = (row(WHOLE)?, row(WINDOWED)?);
    for (from, to) in [(whole, windowed), (windowed, whole)] {
        let mut wrong = good.clone();
        let mut changed = 0;
        for b in wrong
            .contracts
            .iter_mut()
            .flat_map(|c| &mut c.body)
            .filter(|b| b.op == from)
        {
            b.op = to;
            changed += 1;
        }
        assert!(changed > 0, "row {from} is computed by no kernel");
        let why = refusal_of(&text, &wrong)?;
        assert!(
            matches!(
                &why,
                Some(Refusal::Failed {
                    rule: Rule::Bindings,
                    cause: GRAPH,
                    ..
                })
            ),
            "{why:?}"
        );
    }
    Ok(())
}

/// Llama's norm kernel, built for rows of 4,096 numbers, in the place of Gemma's first norm. The
/// width is what refuses it: the plan check does not see that this kernel multiplies by `w` and not
/// by `1 + w`.
#[test]
fn the_first_norm_of_another_width_is_refused() -> Result<(), String> {
    let why = two_layers_from(
        &with_build("rmsnorm_bf16.copy", &catalog(), "ind_86034d73.copy")?,
        PAGES,
    )?;
    assert_eq!(
        why,
        Some((
            Rule::Bindings,
            LENGTHS,
            vec!["coral/rms-norm-plus-one".into()]
        ))
    );
    Ok(())
}

/// The most pages that all paged kernels take, and one more: AMD's attention names its places by
/// 32-bit words, and it is refused. The others would take [`MOST_PAGES`].
#[test]
fn a_pool_one_page_too_large_is_refused() -> Result<(), String> {
    let most = 65_535;
    assert!(most < MOST_PAGES as u64);
    assert_eq!(two_layers_from(&kernels::text(), [most, PAGES[1]])?, None);
    assert_eq!(
        two_layers_from(&kernels::text(), [most + 1, PAGES[1]])?,
        Some((
            Rule::ReachingDefs,
            CAUSE_NOT_ARGS_FACT,
            vec!["coral/attention-scaled".into()]
        ))
    );
    Ok(())
}

/// **The memory of a value that the layer's last norm reads again, used again in between.** The
/// first generated norm adds the residual and the attention's output for itself alone, and the
/// second reads both once more after the feed-forward half. Planted: the frame gives the
/// feed-forward's output the memory of either one, as a builder would that counts the value as
/// stored and its memory as free. The plan verifier refuses the second norm by name.
#[test]
fn a_value_that_is_read_again_from_memory_used_again_is_refused() -> Result<(), String> {
    let text = two_layers()?;
    let good = plans_of(&text, &kernels::text(), PAGES)?;
    let (d, plan) = (&good.deployment, &good.deployment.plans[0]);
    let contract = |u: usize| &d.contracts[plan.units[u].contract.0 as usize];
    let kernels: Vec<usize> = (0..plan.units.len())
        .filter(|u| runs_kernel(d, contract(*u)))
        .collect();
    assert_eq!(kernels.len(), good.plans[0].kernels.len());
    let first = |entry: &str| {
        let at = good.plans[0]
            .kernels
            .iter()
            .position(|k| k.ends_with(entry));
        at.map(|n| kernels[n])
            .ok_or_else(|| format!("no unit of {entry}"))
    };
    let (before, again) = (first("ind_e8dd7a8e.copy")?, first("ind_1fbd4e9c.copy")?);
    let read = |u: usize| -> BTreeSet<u64> {
        contract(u)
            .inputs
            .iter()
            .flat_map(|i| &i.view.cells)
            .map(|c| c.buffer.0)
            .collect()
    };
    // The last unit before the second norm that writes each buffer. No unit writes a weight.
    let mut writer = BTreeMap::<u64, usize>::new();
    for u in 0..again {
        writer.extend(
            contract(u)
                .outputs
                .iter()
                .flat_map(|o| &o.view.cells)
                .map(|c| (c.buffer.0, u)),
        );
    }
    let made = |b: &u64| writer.contains_key(b);
    let twice: Vec<u64> = read(again)
        .intersection(&read(before))
        .copied()
        .filter(made)
        .collect();
    let between = read(again)
        .into_iter()
        .filter(made)
        .max_by_key(|b| writer[b])
        .ok_or("no value")?;
    assert_eq!(twice.len(), 2, "the residual and the attention's output");
    assert!(
        before < writer[&between] && !twice.contains(&between),
        "the feed-forward's output comes in between"
    );
    for value in twice {
        let mut wrong = d.clone();
        let buffers = &mut wrong.plans[0].frame.buffers;
        buffers[between as usize] = buffers[value as usize].clone();
        let why = refusal_of(&text, &wrong)?;
        let Some(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause: CAUSE_WRITER_BETWEEN,
            site,
            ..
        }) = &why
        else {
            return Err(format!("buffer {value}: {why:?}"));
        };
        assert_eq!(
            (site.plan, site.unit.map(|u| u.0)),
            (Some(0), Some(again as u64))
        );
    }
    Ok(())
}
