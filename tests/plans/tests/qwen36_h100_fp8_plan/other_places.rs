//! **A unit that is handed another layer's weight, state or value is refused**, though its launch,
//! its views, its facts and its origin all agree on the wrong one, so that it is one of the
//! target's kernels still: the graph's node and the source of each value tell. With every unit
//! moved alike, the two things have changed places, and the same plans open. So is one whose own
//! two buffers are exchanged, the rows and the weight of a product among them.
use coral_kernel_h100::launch_digests::LAUNCH_DIGESTS;
use coral_test_plans::libraries::Fp8Library;
use coral_model_qwen36::Qwen36Fp8;
use coral_plan_ir::data::{AssertData, ContractData, DeploymentData, SrcData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::model::ModelData;
use coral_plan_schema::origin::DeclarationOriginWire;
use coral_test_plans::admission::{Admission, StartAnswer};
use coral_test_plans::made_up::{self, Kernels};
use coral_test_plans::moved::{exchanged, handed, of_one_size, index_word_buffers_of};
use coral_test_plans::qwen36_h100::{fp8_plans_of, PAGES, PUBLISHED_FP8};
use coral_test_plans::read::ReadPlans;
use coral_test_plans::{config, read};
use coral_qwen36_h100_fp8::H100_QWEN36_FP8;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::LazyLock;

/// The published `config.json` with the first 4 layers: three recurrent ones and an attention.
pub(crate) fn four_layers() -> Result<String, String> {
    let mut all: Value = serde_json::from_str(PUBLISHED_FP8).map_err(|e| e.to_string())?;
    let text = &mut all["text_config"];
    text["layer_types"]
        .as_array_mut()
        .ok_or("no list of layers")?
        .truncate(4);
    text["num_hidden_layers"] = json!(4);
    Ok(all.to_string())
}

/// The plans of those layers for the step of 2 rows and the one of `rows`, as the catalog has them.
fn plans_up_to(rows: u64) -> Result<ReadPlans, String> {
    let mut all = (H100_QWEN36_FP8.catalog)();
    for l in &mut all.batch_buckets {
        l.buckets.retain(|c| [2, rows].contains(&c.tokens));
    }
    fp8_plans_of(&four_layers()?, &all, PAGES)
}

/// The step of 512 rows with prompts beside the one of 2.
static PIECES: LazyLock<Result<ReadPlans, String>> = LazyLock::new(|| plans_up_to(512));

/// The step of 2,048 rows beside the one of 2.
static LONG: LazyLock<Result<ReadPlans, String>> = LazyLock::new(|| plans_up_to(2_048));

/// The plan of `d` for a step of `rows` rows. Parameter 1 of a step's plan counts them. Of the
/// plans for so many, the one with the most units computes the most.
fn step_of(d: &DeploymentData, rows: i64) -> Result<usize, String> {
    let of = |q: &usize| d.plans[*q].frame.params.get(1).is_some_and(|p| p.1 == rows);
    let most = (0..d.plans.len())
        .filter(of)
        .max_by_key(|q| d.plans[*q].units.len());
    most.ok_or_else(|| format!("no plan of {rows} rows"))
}

/// The builds that a contract launches, in order.
fn builds(c: &ContractData) -> Vec<&[u8]> {
    c.events
        .iter()
        .flat_map(|e| &e.launches)
        .map(|l| l.digest.as_slice())
        .collect()
}

/// The names of the builds that a contract launches, in order.
fn build_names(c: &ContractData) -> Vec<&'static str> {
    let hex = |d: &[u8]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let of = |d: String| {
        LAUNCH_DIGESTS
            .iter()
            .find(|(_, x)| *x == d)
            .map_or("a copy", |(n, _)| *n)
    };
    builds(c).into_iter().map(|d| of(hex(d))).collect()
}

/// **Each buffer of a unit exchanged with the same one of another unit that launches the same
/// kernels**: the first such unit before it, in most cases the layer before.
#[test]
fn a_unit_with_another_units_buffer_is_refused() -> Result<(), String> {
    let whole = &PIECES.as_ref().map_err(Clone::clone)?.deployment;
    let q = step_of(whole, 512)?;
    let model = read::model(&Qwen36Fp8, config(&four_layers()?)?)?;
    let start = Admission::<Fp8Library<Kernels>>::of(&model, whole)?;
    let contract = |d: &DeploymentData, u: usize| d.plans[q].units[u].contract.0 as usize;
    let (mut asked, mut legal, mut wrong, mut kinds) = (0, 0, vec![], BTreeSet::new());
    for v in 0..whole.plans[q].units.len() {
        let mine = &whole.contracts[contract(whole, v)];
        let same = |u: &usize| {
            !builds(mine).is_empty()
                && builds(&whole.contracts[contract(whole, *u)]) == builds(mine)
        };
        // One twin for each kind of unit: the plan has the same units layer after layer.
        let Some(u) = (0..v).find(same) else { continue };
        if !kinds.insert(builds(mine).concat()) {
            continue;
        }
        let pairs = handed(mine)
            .into_iter()
            .zip(handed(&whole.contracts[contract(whole, u)]));
        let pairs: BTreeSet<(u64, u64)> = pairs
            .filter_map(|(a, b)| Some((a?.0, b?.0)))
            .filter(|(a, b)| a != b)
            .collect();
        for (own, other) in pairs {
            let to = exchanged(BufferIx(own), BufferIx(other));
            let (one, all) = (start.says_of_one((q, v), &to), start.says_of_all(&to));
            asked += 1;
            let line = format!("unit {v}: buffer {other} of unit {u} for its own {own}");
            let short = |s: &StartAnswer| format!("{s:?}").chars().take(260).collect::<String>();
            println!(
                "{line}: {}\n    in every unit: {}",
                short(&one),
                short(&all)
            );
            if !matches!(one, StartAnswer::NotAPlan(_)) {
                wrong.push(line);
            } else if all == StartAnswer::Opens {
                legal += 1;
            }
        }
    }
    println!(
        "{asked} asked, {} kinds of unit, {legal} open with every unit moved alike",
        kinds.len()
    );
    assert!(asked > 0, "no two units launch the same kernels");
    assert_eq!(
        wrong,
        Vec::<String>::new(),
        "not refused by the check of the plans"
    );
    assert!(legal > 0, "nothing lies elsewhere and opens");
    Ok(())
}

/// **The buffers by which unit `u` of plan `q` hangs together with the rest of its plan**: those of
/// a value that it reads or gives, of a fact that it is told from outside, and of a fact of its own
/// that another unit or the end of the plan takes over. In every other one it works alone: it fills
/// the buffer itself and nobody else looks at it.
fn outside(d: &DeploymentData, q: usize, u: usize) -> BTreeSet<u64> {
    let (plan, unit) = (&d.plans[q], &d.plans[q].units[u]);
    let c = &d.contracts[unit.contract.0 as usize];
    let views = c
        .inputs
        .iter()
        .map(|p| &p.view)
        .chain(c.outputs.iter().map(|o| &o.view));
    let mut all: BTreeSet<u64> = views.flat_map(|v| &v.cells).map(|x| x.buffer.0).collect();
    let mut told = |f: &AssertData| all.extend(index_word_buffers_of(f).into_iter().map(|b| b.0));
    let own = |s: &SrcData| matches!(s, SrcData::Post { unit, .. } if *unit == u as u64);
    for (e, from) in c.events.iter().zip(&unit.int_srcs) {
        e.int_pre
            .iter()
            .zip(&from.srcs)
            .filter(|(_, s)| !own(s))
            .for_each(|(f, _)| told(f));
    }
    let others = plan.units.iter().enumerate().filter(|(v, _)| *v != u);
    let takes = others
        .flat_map(|(_, v)| &v.int_srcs)
        .flat_map(|s| &s.srcs)
        .chain(&plan.exit_srcs);
    for s in takes {
        if let SrcData::Post { unit, event, index } = s {
            if *unit == u as u64 {
                told(&c.events[*event as usize].int_post[*index as usize]);
            }
        }
    }
    all
}

/// **Two buffers of one unit exchanged**, for each two that the launches of each kind of unit are
/// handed: in the launches alone, and in all that its contract and its origin say. The first is
/// another contract than the declared one. The second is the declared kernel with one thing in the
/// other's role, and it opens only where the unit works alone in both ([`outside`]).
///
/// Each pair that is refused is asked again in plans where the smaller buffer is as large as the
/// other, so that no refusal rests on a size.
///
/// `origins` name the kernel of each contract. Answers the kernels that were asked.
fn two_exchanged(
    whole: &DeploymentData,
    q: usize,
    origins: &[Option<DeclarationOriginWire>],
) -> Result<BTreeSet<String>, String> {
    let model = read::model(&Qwen36Fp8, config(&four_layers()?)?)?;
    let made = made_up::origins(whole)?;
    let start = Admission::<Fp8Library<Kernels>>::with_origins(&model, whole, made.clone())?;
    let mut kinds = BTreeSet::new();
    let first_of_its_kind = |u: &usize| {
        let kind = builds(&whole.contracts[whole.plans[q].units[*u].contract.0 as usize]).concat();
        !kind.is_empty() && kinds.insert(kind)
    };
    let units: Vec<usize> = (0..whole.plans[q].units.len())
        .filter(first_of_its_kind)
        .collect();
    let next = AtomicUsize::new(0);
    // The kinds of units side by side: whoever is free takes the next one.
    let hands = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(units.len());
    let all: Vec<Told> = std::thread::scope(|s| {
        let hand = || {
            let mut told = Told::default();
            while let Some(u) = units.get(next.fetch_add(1, Ordering::Relaxed)) {
                let name = origins
                    .get(whole.plans[q].units[*u].contract.0 as usize)
                    .and_then(Option::as_ref);
                exchanged_in(
                    &model,
                    whole,
                    &made,
                    &start,
                    (q, *u),
                    name.map_or("", |o| o.name.as_str()),
                    &mut told,
                );
            }
            told
        };
        let hands: Vec<_> = (0..hands).map(|_| s.spawn(hand)).collect();
        hands
            .into_iter()
            .map(|h| h.join().map_err(|_| "a panic"))
            .collect::<Result<_, _>>()
    })?;
    let sum = |of: fn(&Told) -> usize| all.iter().map(of).sum::<usize>();
    println!(
        "{} exchanged, {} kinds of unit, {} pointers refused by the kernels alone, {} rooms open",
        sum(|t| t.asked),
        units.len(),
        sum(|t| t.by_kernels),
        sum(|t| t.room)
    );
    println!(
        "{} again with both of one size, {} of them of a product of codes and scales",
        sum(|t| t.sized),
        sum(|t| t.products)
    );
    assert!(
        sum(|t| t.products) > 0,
        "no product was asked with its buffers of one size"
    );
    assert!(
        sum(|t| t.by_kernels) > 0,
        "the check of the plans refused each: the declarations were asked of nothing"
    );
    let wrong: Vec<&String> = all.iter().flat_map(|t| &t.wrong).collect();
    assert!(wrong.is_empty(), "taken: {wrong:?}");
    Ok(all.into_iter().flat_map(|t| t.names).collect())
}

/// What [`two_exchanged`] counts.
#[derive(Default)]
struct Told {
    asked: usize,
    by_kernels: usize,
    room: usize,
    sized: usize,
    products: usize,
    wrong: Vec<String>,
    names: BTreeSet<String>,
}

/// [`two_exchanged`] of unit `u` of plan `q`, which runs the kernel `name`.
fn exchanged_in(
    model: &ModelData,
    whole: &DeploymentData,
    made: &[Option<DeclarationOriginWire>],
    start: &Admission<'_, Fp8Library<Kernels>>,
    (q, u): (usize, usize),
    name: &str,
    told: &mut Told,
) {
    let c = &whole.contracts[whole.plans[q].units[u].contract.0 as usize];
    told.names.insert(name.to_string());
    println!("unit {u} is {name}, builds {:?}", build_names(c));
    let (all, said): (BTreeSet<u64>, _) = (
        handed(c).into_iter().flatten().map(|b| b.0).collect(),
        outside(whole, q, u),
    );
    for (n, a) in all.iter().enumerate() {
        for b in all.iter().skip(n + 1) {
            let to = exchanged(BufferIx(*a), BufferIx(*b));
            let (alone, together) = (
                start.says_of_pointers((q, u), &to),
                start.says_of_one((q, u), &to),
            );
            let short = |s: &StartAnswer| format!("{s:?}").chars().take(230).collect::<String>();
            let line = format!("unit {u} {name}: buffers {a} and {b} exchanged");
            println!(
                "{line}: pointers alone {}\n    with all that is said {}",
                short(&alone),
                short(&together)
            );
            told.asked += 1;
            told.by_kernels += usize::from(matches!(alone, StartAnswer::NotTheKernels(_)));
            let alone_in_both = !said.contains(a) && !said.contains(b);
            told.room += usize::from(alone_in_both && together == StartAnswer::Opens);
            if alone == StartAnswer::Opens || (together == StartAnswer::Opens && !alone_in_both) {
                told.wrong.push(line);
                continue;
            }
            // The refusal may only say that the one is smaller. With room for the larger in both it
            // has to say more.
            let Some(roomy) = of_one_size(whole, q, BufferIx(*a), BufferIx(*b)) else {
                continue;
            };
            let Ok(start) =
                Admission::<Fp8Library<Kernels>>::with_origins(model, &roomy, made.to_vec())
            else {
                continue;
            };
            let again = start.says_of_one((q, u), &to);
            println!(
                "{line}, with room for the larger in both: {}",
                short(&again)
            );
            told.sized += 1;
            told.products += usize::from(name.starts_with("fp8_m"));
            if again == StartAnswer::Opens && !alone_in_both {
                told.wrong.push(format!("{line}, both of one size"));
            }
        }
    }
}

/// In the step of 512 rows with prompts.
#[test]
fn two_buffers_of_a_unit_exchanged_are_refused() -> Result<(), String> {
    let read = PIECES.as_ref().map_err(Clone::clone)?;
    let q = step_of(&read.deployment, 512)?;
    println!(
        "kernels {:?}",
        two_exchanged(&read.deployment, q, &read.built.origins)?
    );
    Ok(())
}

/// The same in the step of `rows` rows of [`LONG`]: and `products` are the kernels of codes and
/// scales that it launches.
fn exchanged_at(rows: i64, products: &[&str]) -> Result<(), String> {
    let read = LONG.as_ref().map_err(Clone::clone)?;
    let whole = &read.deployment;
    let q = step_of(whole, rows)?;
    let names = two_exchanged(whole, q, &read.built.origins)?;
    println!("kernels {names:?}");
    let asked: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|n| n.starts_with("fp8_m"))
        .collect();
    assert_eq!(asked, products);
    Ok(())
}

/// In the step of 2,048 rows, whose products take the rows and the weight in two operands of one
/// length.
#[test]
fn two_buffers_of_a_unit_of_a_long_step_exchanged_are_refused() -> Result<(), String> {
    exchanged_at(2048, &["fp8_many1", "fp8_many2", "fp8_many3"])
}

/// In the step of 2 rows, whose products are the other builds.
#[test]
fn two_buffers_of_a_unit_of_a_short_step_exchanged_are_refused() -> Result<(), String> {
    exchanged_at(2, &["fp8_matmul1", "fp8_matmul2", "fp8_matmul3"])
}
