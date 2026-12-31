//! **No operator row of a plan that counts as computing hands its input on.** A kernel is let off
//! the copy cases (class K) where an operator of the class `Rounded` lies before its output
//! (`coral_plan_devices::copied`). The class says what the relation lets through, not what the
//! operator does, so this asks the operator itself, for each such row of the plans, operator and
//! words: the oracle (`tools/coral-oracle`) computes its exact result on fixed numbers, and no
//! number of it may be one of the inputs. A row that says `OpSpec::may_hand_on` keeps its copy
//! cases and is not asked. Planted: a sum of one addend and two operators that copy are found out
//! here.
//!
//! Each operator keeps its words; only how many rows or results it has is cut to two, since each is
//! made like the next.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_llama31_h100::{H100, H100_TWO};
use coral_qwen36_h100::H100_QWEN36;
use coral_oracle::oracle::{node, Members, Op, Term};
use coral_block_diffusion_plugins::BlockLibrary;
use coral_test_plans::libraries::Fp8Library;
use coral_model_llama31::{tp2::HALVES, Llama31};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::plugin::list::IdList;
use coral_graph_ir::plugin::op::{OpClass, OpList};
use coral_plan_ir::plugin::Library;
use coral_plan_schema::token_step::TokenFamily;
use coral_test_plans::qwen36::TinyPart;
use coral_test_plans::qwen36_h100::{PUBLISHED, PUBLISHED_FP8};
use coral_test_plans::read::ReadPlans;
use coral_test_plans::{
    block, config, deepseek, gemma3, gemma3_27b, h100, llama, qwen36, qwen36_h100, tiny,
};
use coral_qwen36_h100_fp8::H100_QWEN36_FP8;
use std::collections::{BTreeMap, BTreeSet};

/// The steps that an operand of a cache holds. One alone would be handed on by any attention.
const STEPS: usize = 3;

/// The quantizer gives a block's largest number back, for each number of the block near it: its
/// code is the format's largest, times the scale made from that number. The output has other cells
/// than the input, so no copy case is asked there.
const LARGEST_OF_A_BLOCK: &str = "coral/quant-fp8-e4m3";

/// `op` with two of its rows and two of its results where it has more.
fn cut(op: Op) -> Op {
    let two = |n: usize| n.min(2);
    match op {
        Op::Matmul { places, out, inner } => Op::Matmul {
            places: two(places),
            out: two(out),
            inner,
        },
        Op::RmsNorm {
            places,
            width,
            eps_num,
            eps_den,
            offset,
        } => Op::RmsNorm {
            places: two(places),
            width,
            eps_num,
            eps_den,
            offset,
        },
        Op::Rotate { places, heads, dim } => Op::Rotate {
            places: two(places),
            heads,
            dim,
        },
        Op::RotatePairs { places, heads, dim } => Op::RotatePairs {
            places: two(places),
            heads,
            dim,
        },
        Op::Attention(a) => {
            let places = two(a.places);
            Op::Attention(coral_oracle::oracle::attention::Attention { places, ..a })
        }
        Op::ExpertProduct {
            mut words,
            chosen,
            count,
            parts,
        } => {
            words.out = two(words.out);
            Op::ExpertProduct {
                words,
                chosen,
                count,
                parts,
            }
        }
        same => same,
    }
}

/// `n` numbers with 24 bits, from 1 to 1.5 in size and of either sign, other ones for each `seed`.
fn numbers(n: usize, seed: usize) -> Vec<f64> {
    let share = |i: usize| {
        ((i + 1) as f64 * 0.618_033_988_749_895 + seed as f64 * 0.414_213_562_373_095).fract()
    };
    (0..n)
        .map(|i| {
            f64::from((1.0 + share(i) / 2.0) as f32)
                * if share(7 * i + 3) < 0.5 { -1.0 } else { 1.0 }
        })
        .collect()
}

/// `n` whole numbers from `first` on.
fn integers(n: usize, first: usize) -> Vec<f64> {
    (first..first + n).map(|i| i as f64).collect()
}

/// The operands of `op`, each a list of members, all of numbers that the operator takes.
fn operands(op: &Op) -> Vec<Vec<Vec<f64>>> {
    let of = |lens: &[usize]| {
        lens.iter()
            .enumerate()
            .map(|(i, n)| vec![numbers(*n, i)])
            .collect::<Vec<_>>()
    };
    let steps = |n: usize, seed: usize| {
        (0..STEPS)
            .map(|s| numbers(n, seed + 10 * s))
            .collect::<Vec<_>>()
    };
    match op {
        Op::Matmul { places, out, inner } => of(&[places * inner, out * inner]),
        Op::RmsNorm { places, width, .. } => of(&[places * width, *width]),
        Op::Add { length, count } => of(&vec![*length; *count]),
        Op::GatedSilu { length, .. } | Op::GatedGelu { length } => of(&[*length, *length]),
        Op::Scale { length, .. } => of(&[*length]),
        Op::Rotate { places, heads, dim } => {
            of(&[places * heads * dim, places * dim, places * dim])
        }
        Op::RotatePairs { places, heads, dim } => {
            of(&[places * heads * dim, places * dim / 2, places * dim / 2])
        }
        Op::Turn { places, half, .. } => vec![vec![integers(*places, 5)], vec![numbers(*half, 1)]],
        Op::Attention(a) => {
            let cache = a.places * a.kv_heads * a.dim;
            let mut all = vec![
                vec![numbers(a.places * a.heads * a.dim, 0)],
                steps(cache, 1),
                steps(cache, 2),
            ];
            if a.skip {
                all.push(vec![vec![0.0; a.places]; STEPS]);
            }
            all
        }
        Op::AttendLatent(a) => {
            let weight = a.heads * (a.nope + a.value) * a.latent;
            let mut all = of(&[
                a.places * a.heads * a.nope,
                a.places * a.heads * a.rope,
                weight,
            ]);
            all.extend([steps(a.places * a.latent, 3), steps(a.places * a.rope, 4)]);
            all
        }
        Op::ConvStep { channels, taps, .. } => {
            of(&[channels * taps, *channels, channels * (taps + 1)])
        }
        Op::GatedDelta { sizes, .. } => {
            let n = sizes.v_heads;
            of(&[n * sizes.matrix(), sizes.row_len(), n, n, n, n])
        }
        Op::GatedDeltaRead { sizes, .. } => of(&[sizes.v_heads * sizes.matrix(), sizes.row_len()]),
        Op::GatedSigmoid { gates, each, .. } => of(&[*gates, gates * each]),
        Op::ExpertWeights {
            experts, chosen, ..
        } => vec![vec![numbers(*experts, 0)], vec![integers(*chosen, 0)]],
        Op::ExpertProduct {
            words,
            chosen,
            count,
            parts,
        } => {
            let rows = if words.own { *chosen } else { 1 };
            let picks = integers((*chosen).min(*count), words.from);
            let picks = picks.iter().copied().cycle().take(*chosen).collect();
            let mut all = vec![vec![numbers(rows * words.inner, 0)], vec![picks]];
            all.extend(
                (0..*parts).map(|p| vec![numbers(count / parts * words.out * words.inner, 2 + p)]),
            );
            all
        }
        Op::ExpertSum { chosen, width } => of(&[*chosen, chosen * width]),
        Op::QuantFp8(q) => of(&[q.places * q.width]),
        Op::Slice { rows, columns, .. } => of(&[rows * columns]),
        Op::Lookup {
            places,
            rows,
            width,
        } => vec![vec![integers(*places, 0)], vec![numbers(rows * width, 1)]],
        other => panic!("{}: which operands does it take?", other.id()),
    }
}

/// What the exact result of an operator has of its inputs.
#[derive(Debug, PartialEq)]
struct HandedOn {
    /// How many numbers the result has.
    of: usize,
    /// How many of them are numbers of an input.
    old: usize,
    /// How many different numbers those are.
    different: usize,
}

/// That of the operator `id` with the words `words`, on fixed inputs.
fn handed_on(id: &str, words: &[u64]) -> Result<HandedOn, String> {
    let op = cut(Op::from_attributes(id, words)?.0);
    let operands = operands(&op);
    let args: Vec<Members<'_>> = operands
        .iter()
        .map(|members| {
            Members(
                members
                    .iter()
                    .map(|m| Term {
                        values: m,
                        bounds: &[],
                    })
                    .collect(),
            )
        })
        .collect();
    let inputs: BTreeSet<u64> = operands
        .iter()
        .flatten()
        .flatten()
        .map(|x| x.to_bits())
        .collect();
    let result = node(&op, &args)
        .map_err(|e| format!("{id} {words:?}: {e}"))?
        .values;
    let old: Vec<u64> = result
        .iter()
        .map(|x| x.to_bits())
        .filter(|x| inputs.contains(x))
        .collect();
    Ok(HandedOn {
        of: result.len(),
        old: old.len(),
        different: old.iter().collect::<BTreeSet<_>>().len(),
    })
}

/// Every operator row of `d` that counts as computing gives new numbers, `d` being plans of the
/// library `L`. The rows of the class `Rounded` that keep their copy cases are not asked and are
/// returned, by operator, with their words.
fn asked<L: Library>(name: &str, d: &DeploymentData) -> Result<BTreeMap<String, Vec<u64>>, String> {
    let (mut kept, mut computing) = (BTreeMap::new(), 0);
    let rows: BTreeSet<(&str, &[u64])> = d
        .policy
        .ops
        .iter()
        .map(|r| (r.id.as_str(), r.attributes.as_slice()))
        .collect();
    for (id, words) in rows {
        let at =
            <L::Ops as IdList>::find(id).ok_or_else(|| format!("{name}: {id} is not linked"))?;
        if <L::Ops as OpList>::class_at_exec(at, words) != Some(OpClass::Rounded) {
            continue;
        }
        if <L::Ops as OpList>::may_hand_on_at(at, words) {
            kept.insert(id.to_string(), words.to_vec());
            continue;
        }
        let x = handed_on(id, words)?;
        let most = if id == LARGEST_OF_A_BLOCK {
            x.of / words[2] as usize
        } else {
            0
        };
        assert!(
            x.of > 0 && x.different <= most,
            "{name}: {id} {words:?}: {x:?}"
        );
        computing += 1;
    }
    println!("{name}: {computing} operator rows compute; kept: {kept:?}");
    assert!(computing > 0, "{name}: no row was asked");
    Ok(kept)
}

/// [`asked`] of the plans `d`. None of them has a row that keeps its copy cases: a graph reads the
/// cosines and the sines of its angles from a table.
fn check_no_rounded_rows(name: &str, d: &DeploymentData) -> Result<(), String> {
    assert_eq!(asked::<Fp8Library>(name, d)?, BTreeMap::new(), "{name}");
    Ok(())
}

#[test]
fn of_llama_on_the_mi210() -> Result<(), String> {
    check_no_rounded_rows("Llama 3.1 8B on one MI210", &llama::plans(1)?.deployment)?;
    check_no_rounded_rows("Llama 3.1 8B on two MI210s", &llama::plans(2)?.deployment)?;
    check_no_rounded_rows("Llama 3.1 8B, fed", &llama::fed_plans()?.deployment)
}

#[test]
fn of_llama_on_the_h100() -> Result<(), String> {
    let p = h100::plans_of(llama::EIGHT_B, &(H100.catalog)(), h100::PAGES)?;
    check_no_rounded_rows("Llama 3.1 8B on one H100", &p.deployment)?;
    let model = Llama31
        .read(config(llama::EIGHT_B)?)
        .map_err(|e| format!("{e:?}"))?;
    let mut at = h100::placement(2 * h100::PAGES);
    at.devices.push(at.devices[0] + 1);
    let p = plans_on_gpus(
        &model,
        &Parallelism::of(&[2], &HALVES),
        &(H100_TWO.catalog)(),
        &at,
    )
    .map(ReadPlans::from)
    .map_err(|e| format!("{e:?}"))?;
    check_no_rounded_rows("Llama 3.1 8B on two H100s", &p.deployment)
}

#[test]
fn of_gemma() -> Result<(), String> {
    check_no_rounded_rows("Gemma 3 27B", &gemma3_27b::whole()?.deployment)?;
    check_no_rounded_rows("the small Gemma 3", &gemma3::build_paged()?.deployment)
}

#[test]
fn of_qwen36_on_the_h100() -> Result<(), String> {
    let p = qwen36_h100::plans_of(
        PUBLISHED,
        &qwen36_h100::with_classes_up_to(8, (H100_QWEN36.catalog)()),
        qwen36_h100::PAGES,
    )?;
    check_no_rounded_rows("Qwen3.6-35B-A3B", &p.deployment)
}

#[test]
fn of_qwen36_with_fp8_weights() -> Result<(), String> {
    let p = qwen36_h100::fp8_plans_of(
        PUBLISHED_FP8,
        &(H100_QWEN36_FP8.catalog)(),
        qwen36_h100::PAGES,
    )?;
    check_no_rounded_rows("Qwen3.6-35B-A3B-FP8", &p.deployment)
}

#[test]
fn of_the_small_models() -> Result<(), String> {
    let whole = qwen36::build_plans(&qwen36::model(TinyPart::Whole)?, &qwen36::classes(8))?;
    check_no_rounded_rows("the small Qwen3.6", &whole.deployment)?;
    check_no_rounded_rows(
        "the small DeepSeek-V2-Lite",
        &deepseek::plans(1, &deepseek::CLASSES)?.deployment,
    )?;
    check_no_rounded_rows(
        "DeepSeek-V2-Lite",
        &deepseek::plans_of(deepseek::published_sizes()?, &deepseek::CLASSES)?.deployment,
    )?;
    check_no_rounded_rows(
        "the small model with pages",
        &tiny::paged::build_paged()?.deployment,
    )?;
    let blocks = asked::<BlockLibrary>(
        "the block diffusion model",
        &block::plans(block::smallest())?.data,
    )?;
    assert_eq!(blocks, BTreeMap::new());
    Ok(())
}

/// The quantizer with other blocks, and with a scale that is a power of two.
#[test]
fn of_the_quantizer() -> Result<(), String> {
    for words in [[1, 2048, 128, 0], [2, 4096, 128, 0], [1, 2048, 2048, 1]] {
        let x = handed_on(LARGEST_OF_A_BLOCK, &words)?;
        assert!(
            x.different <= x.of / words[2] as usize && x.old < x.of / 4,
            "{words:?}: {x:?}"
        );
    }
    Ok(())
}

/// Planted: what copies is found out by its numbers, whatever class it names.
#[test]
fn a_copy_is_found_out() -> Result<(), String> {
    let (one_addend, slice, table): (&[u64], &[u64], &[u64]) =
        (&[64, 1, 0], &[2, 64, 16, 32], &[2, 100, 32]);
    for (id, words) in [
        ("coral/add", one_addend),
        ("coral/slice", slice),
        ("coral/lookup", table),
    ] {
        let x = handed_on(id, words)?;
        assert!(x.of > 0 && x.old == x.of, "{id}: {x:?}");
    }
    assert_eq!(
        handed_on("coral/add", &[64, 2, 0])?,
        HandedOn {
            of: 64,
            old: 0,
            different: 0
        },
        "a sum of two"
    );
    let at = <<Fp8Library as Library>::Ops as IdList>::find("coral/add").ok_or("no sum")?;
    let kept = |words: &[u64]| <<Fp8Library as Library>::Ops as OpList>::may_hand_on_at(at, words);
    assert!(
        kept(one_addend) && !kept(&[64, 2, 0]),
        "a sum of one addend keeps its copy cases"
    );
    Ok(())
}
