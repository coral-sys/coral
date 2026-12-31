//! **A launch of FlashAttention-3 has the blocks that vLLM's own host code gives it for the same
//! arguments**, in every step plan of every target that `coral serve` has on an H100. Which size a
//! launch is for stands in its arguments: how many requests, rows and heads, and how the join finds
//! a request. So no list says here which sizes are asked, and a new one is asked as soon as some
//! plan has it.
//!
//! The kernel table says what is of this family: an entry `fa3_` with its launch digest. An
//! attention contract of a plan on an H100 without one is another family's (FlashMLA's); a launch
//! whose digest is in no table at all is refused by verified startup, which loads no build that its
//! lists do not name.
//!
//! A kernel takes its work from the number of its blocks and refuses nothing: with a block too few
//! a request keeps what lay in its rows before, and every other request is right. The kernel's own
//! test says whether the launch of one size is right; this one says it of all that are served.
//!
//! The later tests ask the same of every launch of the other kernels, on an MI210, on an H100 and
//! in DeepSeek-V4's plans, by the rules of `mi210`, `h100` and `deepseek4`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_kernel_h100::binaries::code;
use coral_kernel_h100::launch_digests::LAUNCH_DIGESTS;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{AffineData, ArgData, LaunchData};
use coral_plan_schema::binary::Binary;
use coral_server_command::hex;
use std::sync::Arc;

#[path = "vendor_grids/deepseek4.rs"]
mod deepseek4;
#[path = "vendor_grids/h100.rs"]
mod h100;
#[path = "vendor_grids/mi210.rs"]
mod mi210;
use mi210::{items_of, Size};
use crate::served_plans::{each_served, known, served, ServedPlans};

/// The rows and the numbers of a head that one block of the join takes
/// (`flash_fwd_combine_kernel.h`, the build's tile).
const JOIN_TILE: [i64; 2] = [8, 128];

/// `a`, if it is a number.
fn constant_of(a: &AffineData) -> Result<i64, String> {
    let l = &a.linear;
    if a.words.is_empty() && l.terms.is_empty() && l.stride_terms.is_empty() {
        Ok(l.constant)
    } else {
        Err("a number of the launch that hangs on a word or on the step".into())
    }
}

/// A launch and the build that it runs.
struct Launched<'a> {
    build: &'a Binary,
    launch: &'a LaunchData,
}

impl Launched<'_> {
    /// The launch's number for the parameter `name`.
    fn number(&self, name: &str) -> Result<i64, String> {
        let at = self.build.params.iter().position(|p| p.name == name);
        match at.and_then(|i| self.launch.args.get(i)) {
            Some(ArgData::Scalar { value, .. }) => constant_of(value),
            _ => Err(format!("{}: no number {name}", self.build.entry)),
        }
    }

    /// The blocks that vLLM's host code launches for these arguments.
    fn blocks(&self) -> Result<[i64; 3], String> {
        match self.build.entry {
            // The work of a step is laid out by one block.
            e if e.starts_with("fa3_prepare_") => {
                // Of each 32 threads the last one serves nobody (`flash_prepare_scheduler.cu`,
                // `kNumBatchPerWarp`): a build with too few leaves requests without a part of the
                // work.
                let requests = self.number("num_batch")?;
                let threads = i64::try_from(self.build.block[0]).map_err(|e| e.to_string())?;
                if requests > threads / 32 * 31 {
                    return Err(format!(
                        "{e}: {requests} requests, and its {threads} threads serve fewer"
                    ));
                }
                Ok([1, 1, 1])
            }
            // One block a processor (`get_grid_shape` of the scheduler).
            e if e.starts_with("fa3_fwd_") => Ok([self.number("params.hw_info.sm_count")?, 1, 1]),
            // `get_grid_shape` of `flash_fwd_combine_kernel.h`. The rows of the longest request are
            // told as all rows.
            e if e.starts_with("fa3_combine_") => {
                let [requests, rows, heads, head] = [
                    "params.b",
                    "params.seqlen_divmod.divisor",
                    "params.head_divmod.divisor",
                    "params.shape_O_partial.1",
                ]
                .map(|name| self.number(name));
                let (requests, rows, heads, head) = (requests?, rows?, heads?, head?);
                let up = |n: i64, by: i64| (n + by - 1) / by;
                let (tiles, wide) = (up(rows * heads, JOIN_TILE[0]), up(head, JOIN_TILE[1]));
                let counts = requests > 2;
                if self.number("params.scheduler_params.algo")? != i64::from(counts) {
                    return Err(format!("{e}: {requests} requests, found by the wrong way"));
                }
                // By the count one tile more for each request. By the place in the grid one layer
                // for each request.
                Ok(if counts {
                    [tiles + requests, wide, 1]
                } else {
                    [tiles, wide, requests]
                })
            }
            e => Err(format!("{e}: no rule here says how many blocks it takes")),
        }
    }

    /// What is wrong with the launch's blocks.
    fn wrong(&self) -> Result<Option<String>, String> {
        let grid = self
            .launch
            .grid
            .iter()
            .map(constant_of)
            .collect::<Result<Vec<_>, _>>()?;
        let should = self.blocks()?;
        Ok((grid != should).then(|| {
            format!(
                "{}: {grid:?} blocks, and vLLM launches {should:?}",
                self.build.entry
            )
        }))
    }
}

/// The build of FlashAttention-3 that `launch` runs, if it runs one. The error: an entry with a
/// digest that the kernel table has no build for.
fn of_attention(launch: &LaunchData) -> Result<Option<Launched<'_>>, String> {
    let digest = hex(&launch.digest);
    let own = LAUNCH_DIGESTS
        .iter()
        .find(|(entry, own)| entry.starts_with("fa3_") && *own == digest);
    let Some((entry, _)) = own else {
        return Ok(None);
    };
    let build = code::ALL.iter().copied().find(|b| b.entry == *entry);
    let build = build.ok_or_else(|| format!("{entry}: a launch digest and no build"))?;
    Ok(Some(Launched { build, launch }))
}

/// The launch that a planted fault changes, which is one of this family.
fn planted_on(launch: &LaunchData) -> Launched<'_> {
    of_attention(launch)
        .expect("its build")
        .expect("a launch of the attention")
}

/// Every such launch of every plan has vLLM's blocks. Planted, on a launch that is right for 8
/// requests: told of 2, it lacks the layer of the second one, so a server would give the second of
/// two requests wrong words; with that layer it is right again. A launch that finds a request the
/// way of more than 2 requests, but is told of 2, is refused, and so is a preparing build with too
/// few threads.
#[test]
fn each_launch_of_the_attention_has_the_vendors_blocks() -> Result<(), String> {
    let mut sizes = std::collections::BTreeSet::new();
    let (mut join, mut prepared): (Option<LaunchData>, Option<LaunchData>) = (None, None);
    for s in each_served(|_| true)? {
        let s = s?;
        let d = &s.deployment;
        for (p, plan) in d.plans.iter().enumerate() {
            let contracts = plan
                .units
                .iter()
                .filter_map(|u| d.contracts.get(u.contract.0 as usize));
            for launch in contracts.flat_map(|c| &c.events).flat_map(|e| &e.launches) {
                let Some(l) = of_attention(launch)? else {
                    continue;
                };
                if let Some(why) = l.wrong()? {
                    return Err(format!("{}, plan {p}: {why}", s.name()));
                }
                if l.build.entry.starts_with("fa3_combine_") {
                    let of = l.number("params.b")?;
                    sizes.insert((l.build.entry, of));
                    // One whose heads fill one block across; DeepSeek's latents take four.
                    if of == 8 && l.number("params.shape_O_partial.1")? == JOIN_TILE[1] {
                        join = Some(launch.clone());
                    }
                } else {
                    let prepares = l.build.entry.starts_with("fa3_prepare_");
                    sizes.insert((
                        l.build.entry,
                        if prepares { l.number("num_batch")? } else { 0 },
                    ));
                    if l.build.entry == "fa3_prepare_varlen_w1" {
                        prepared = Some(launch.clone());
                    }
                }
            }
        }
    }
    println!("asked: {sizes:?}");
    let mut planted = join.ok_or("no served plan joins the parts of 8 requests")?;
    let set = |l: &mut LaunchData, name: &str, to: i64| {
        let build = planted_on(l).build;
        let at = build
            .params
            .iter()
            .position(|p| p.name == name)
            .expect(name);
        let ArgData::Scalar { value, .. } = &mut l.args[at] else {
            panic!("{name} is a number")
        };
        value.linear.constant = to;
    };
    set(&mut planted, "params.b", 2);
    let said = planted_on(&planted).wrong();
    assert!(
        said.as_ref()
            .is_err_and(|why| why.contains("found by the wrong way")),
        "{said:?}"
    );
    set(&mut planted, "params.scheduler_params.algo", 0);
    planted.grid[0].linear.constant -= 8;
    let said = planted_on(&planted).wrong()?;
    assert!(
        said.as_ref()
            .is_some_and(|why| why.contains(", 1, 1] blocks") && why.contains(", 1, 2]")),
        "{said:?}"
    );
    planted.grid[2].linear.constant = 2;
    assert_eq!(planted_on(&planted).wrong()?, None);
    // The build of 32 threads serves 31 requests and no more.
    let mut planted = prepared.ok_or("no served plan prepares by the smallest build")?;
    set(&mut planted, "num_batch", 31);
    assert_eq!(planted_on(&planted).wrong()?, None);
    set(&mut planted, "num_batch", 32);
    let said = planted_on(&planted).wrong();
    assert!(
        said.as_ref().is_err_and(|why| why.contains("serve fewer")),
        "{said:?}"
    );
    Ok(())
}

/// How the blocks of a launch follow from what it is told and from the size of its step.
type Rule = fn(&Binary, &LaunchData, Size) -> Result<Vec<i64>, String>;

/// What is wrong with the blocks of `launch` by `rule`; both grids without the ones at their end.
fn wrong(
    rule: Rule,
    build: &Binary,
    launch: &LaunchData,
    size: Size,
) -> Result<Option<String>, String> {
    let short = |mut g: Vec<i64>| {
        while g.len() > 1 && g.last() == Some(&1) {
            g.pop();
        }
        g
    };
    let has = short(
        launch
            .grid
            .iter()
            .map(constant_of)
            .collect::<Result<_, _>>()?,
    );
    let should = short(rule(build, launch, size)?);
    Ok((has != should).then(|| {
        format!(
            "{}, {size:?}: {has:?} blocks, and its own formula gives {should:?}",
            build.entry
        )
    }))
}

/// A launch of a plan, its build and the size of its step.
type Asked = (&'static Binary, LaunchData, Size);

/// Every launch of every serving plan of `plans`, each asked by `rule` at the plan's largest step.
/// The error: all that are wrong, each once.
fn ask_all(
    device: &str,
    plans: &[Arc<ServedPlans>],
    builds: &[&'static Binary],
    digests: &[(&str, &str)],
    rule: Rule,
) -> Result<Vec<Asked>, String> {
    let (mut asked, mut wrongs) = (
        Vec::new(),
        std::collections::BTreeMap::<String, String>::new(),
    );
    for s in plans {
        let d = &s.deployment;
        for (p, (plan, out)) in d.plans.iter().zip(&s.built.plans).enumerate() {
            let PlanRole::Serving(class) = &out.role else {
                continue;
            };
            let most: Vec<i64> = plan.frame.params.iter().map(|x| x.1).collect();
            let requests = i64::try_from(class.requests).map_err(|e| e.to_string())?;
            for c in plan
                .units
                .iter()
                .filter_map(|u| d.contracts.get(u.contract.0 as usize))
            {
                let (mut written, mut few, mut room) = (None, None, None);
                // A copy has no blocks.
                for launch in c
                    .events
                    .iter()
                    .flat_map(|e| &e.launches)
                    .filter(|l| !l.grid.is_empty())
                {
                    let digest = hex(&launch.digest);
                    let own = digests.iter().find(|(_, own)| *own == digest);
                    let entry = own
                        .ok_or_else(|| format!("{}, plan {p}: a launch of no build", s.name()))?
                        .0;
                    // hipBLASLt and cuBLASLt cut their products themselves, and so do RCCL and NCCL
                    // their sums and exchanges.
                    if ["lt_", "rccl_", "nccl_"]
                        .iter()
                        .any(|of| entry.starts_with(of))
                    {
                        continue;
                    }
                    let build = builds
                        .iter()
                        .find(|b| b.entry == entry)
                        .ok_or_else(|| format!("{entry}: no build"))?;
                    let size = Size {
                        requests,
                        items: items_of(c, &most)?,
                        written,
                        few,
                        room,
                    };
                    // V4's activation has the parameter as a pointer, and is given none.
                    let told = |a: &ArgData| matches!(a, ArgData::Scalar { .. });
                    let at = build
                        .params
                        .iter()
                        .position(|p| p.name == "num_valid_tokens");
                    if at.and_then(|i| launch.args.get(i)).is_some_and(told) {
                        written = Some(mi210::given(build, launch, "num_valid_tokens")?);
                    }
                    // The pair's rows end at `room`, and its launches are for a whole block of the
                    // other kernel.
                    if build.entry == "starts_parted" {
                        few = Some(mi210::given(build, launch, "room")? + 1);
                    }
                    // Here the pair has the rows of a page for each request.
                    if build.entry == "prompts_parted" {
                        few = Some(mi210::given(build, launch, "room")?);
                    }
                    if build.entry.starts_with("latent_sides_") {
                        room = Some(mi210::given(build, launch, "room")?);
                    }
                    if let Some(why) = wrong(rule, build, launch, size).unwrap_or_else(Some) {
                        wrongs
                            .entry(why)
                            .or_insert_with(|| format!("{}, plan {p}", s.name()));
                    }
                    asked.push((*build, launch.clone(), size));
                }
            }
        }
    }
    let of: std::collections::BTreeSet<_> = asked.iter().map(|a| a.0.entry).collect();
    println!(
        "{device}, asked: {} launches of {} builds, {of:?}",
        asked.len(),
        of.len()
    );
    if wrongs.is_empty() {
        Ok(asked)
    } else {
        wrongs
            .iter()
            .for_each(|(why, at)| println!("wrong: {at}: {why}"));
        Err(format!(
            "{} kinds of launches are wrong, each on a line above",
            wrongs.len()
        ))
    }
}

/// A launch of `kernel` in a step of some requests with an item each.
fn of_a_token_each(asked: &[Asked], kernel: &str) -> Asked {
    let of =
        |(b, _, s): &&Asked| b.entry.starts_with(kernel) && s.requests > 1 && s.items == s.requests;
    asked
        .iter()
        .find(of)
        .unwrap_or_else(|| panic!("no {kernel} in a step of a word each"))
        .clone()
}

/// The launches of `kernels`, each with a block less, are refused.
fn a_block_less_is_refused(rule: Rule, asked: &[Asked], kernels: &[&str]) {
    for kernel in kernels {
        let (build, mut launch, size) = of_a_token_each(asked, kernel);
        launch.grid[0].linear.constant -= 1;
        let said = wrong(rule, build, &launch, size);
        assert!(
            matches!(&said, Ok(Some(why)) if why.contains(" blocks, and its own formula"))
                || said.as_ref().is_err_and(|why| why.contains("a list of")),
            "{kernel}: {said:?}"
        );
    }
}

/// **Every launch of Llama's plans on an MI210 has the blocks of its kernel's own formula**
/// ([`mi210::blocks`]), at the plan's largest step. Planted, on launches that are right: an
/// attention with a tile too few for one of its requests, a join of the parts without the last row,
/// and one told of a request less.
#[test]
fn each_launch_of_llama_on_an_mi210_has_the_blocks_of_its_kernels_formula() -> Result<(), String> {
    let asked = ask_mi210(|name| !name.contains("gemma3"))?;
    a_block_less_is_refused(
        mi210::blocks,
        &asked,
        &["vua_decode_", "vua_reduce_", "embed_gather_"],
    );
    let (build, launch, size) = of_a_token_each(&asked, "vua_decode_");
    let said = wrong(
        mi210::blocks,
        build,
        &launch,
        Size {
            requests: size.requests - 1,
            ..size
        },
    );
    assert!(
        said.as_ref()
            .is_err_and(|why| why.contains("told of num_seqs")),
        "{said:?}"
    );
    // The pair that has a part of the step's rows, with the blocks for one of its own fewer.
    for kernel in ["vua_decode_", "vua_reduce_"] {
        let of = |(b, _, s): &&Asked| b.entry.starts_with(kernel) && s.few.is_some();
        let (build, mut launch, size) = asked
            .iter()
            .find(of)
            .ok_or("no pair with a part of the rows")?
            .clone();
        launch.grid[0].linear.constant -= 1;
        let said = wrong(mi210::blocks, build, &launch, size)?;
        assert!(
            said.is_some_and(|why| why.contains(" blocks, and its own formula")),
            "{kernel}"
        );
    }
    Ok(())
}

/// **The same of Gemma 3's.** A test for each server, and one for its pictures: all of an MI210's
/// plans together take longer than a check waits for one.
#[test]
fn each_launch_of_gemma_text_on_an_mi210_has_the_blocks_of_its_kernels_formula(
) -> Result<(), String> {
    let asked = ask_mi210(|name| name.contains("gemma3") && !name.contains("pictures"))?;
    a_block_less_is_refused(mi210::blocks, &asked, &["vua_decode_"]);
    Ok(())
}

/// **The same of Gemma 3's with pictures.**
#[test]
fn each_launch_of_gemma_with_pictures_on_an_mi210_has_the_blocks_of_its_kernels_formula(
) -> Result<(), String> {
    let asked = ask_mi210(|name| name.contains("gemma3") && name.contains("pictures"))?;
    a_block_less_is_refused(mi210::blocks, &asked, &["vua_decode_"]);
    Ok(())
}

/// Every launch of the plans of the targets on an MI210 whose name `of` takes.
fn ask_mi210(of: fn(&str) -> bool) -> Result<Vec<Asked>, String> {
    use coral_kernel_mi210::{binaries::code::ALL, launch_digests::LAUNCH_DIGESTS};
    let plans = served(|t| t.name.starts_with("mi210") && of(t.name))?;
    ask_all("mi210", &plans, ALL, LAUNCH_DIGESTS, mi210::blocks)
}

/// **The same on an H100** ([`h100::blocks`]), where FlashAttention-3 has its own test above.
/// Planted: a convolution's step without the blocks of its last request, a row that nobody looks
/// up, one whose experts nobody chooses, the experts' activation with a block a row of the step,
/// where each row has several experts, and the product over the places of long prompts told of
/// fewer than were dealt out, but of a multiple of the step's rows.
#[test]
fn each_launch_on_an_h100_has_the_blocks_of_its_kernels_formula() -> Result<(), String> {
    let rule: Rule = |build, launch, size| {
        if build.entry.starts_with("fa3_") {
            Launched { build, launch }.blocks().map(Vec::from)
        } else {
            h100::blocks(build, launch, size)
        }
    };
    let asked = ask_all(
        "h100",
        &served(|t| t.name.starts_with("h100"))?,
        code::ALL,
        LAUNCH_DIGESTS,
        rule,
    )?;
    a_block_less_is_refused(
        h100::blocks,
        &asked,
        &["gdn_conv_upd_", "embed_gather_", "moe_gated_up_"],
    );
    // Those that the FP8 weights alone have.
    a_block_less_is_refused(
        h100::blocks,
        &asked,
        &[
            "act8_",
            "add_rmsnorm_fp8_",
            "dg1d2d_",
            "dgswab_",
            "gdn_gated_norm_",
            "q36_fp8_",
            "vllm034_silu_mul_fp8_",
        ],
    );
    // And those of the steps over draft tokens and of the long prompts of DeepSeek-V2-Lite, which
    // have no word each.
    for kernel in [
        "gdn_mtp_post_conv_",
        "conv_guess_states_",
        "gdn_guess_tables_",
        "latent_sides_",
        "latent_gather_",
        "latent_keys_",
    ] {
        let of = |(b, _, s): &&Asked| b.entry.starts_with(kernel) && s.requests > 1;
        let (build, mut launch, size) = asked.iter().find(of).ok_or(kernel)?.clone();
        launch.grid[0].linear.constant -= 1;
        let said = wrong(h100::blocks, build, &launch, size)?;
        assert!(
            said.is_some_and(|why| why.contains(" blocks, and its own formula")),
            "{kernel}"
        );
    }
    let of_experts = |(b, _, s): &&Asked| {
        b.entry.starts_with("vllm034_silu_") && s.written.is_some_and(|w| w > s.items)
    };
    let (build, mut launch, size) = asked
        .iter()
        .find(of_experts)
        .ok_or("no activation of several experts a row")?
        .clone();
    launch.grid[0].linear.constant = size.items;
    assert!(wrong(h100::blocks, build, &launch, size)?
        .is_some_and(|why| why.contains(" blocks, and its own formula")));
    let of_places = |(b, _, s): &&Asked| {
        b.entry.starts_with("fmoe_ep_") && s.room.is_some_and(|r| r % s.items != 0)
    };
    let (build, mut launch, size) = asked
        .iter()
        .find(of_places)
        .ok_or("no product over dealt out places")?
        .clone();
    let at = build
        .params
        .iter()
        .position(|p| p.name == "num_valid_tokens")
        .ok_or("no count of places")?;
    let ArgData::Scalar { value, .. } = &mut launch.args[at] else {
        panic!("the count of places is a number")
    };
    value.linear.constant = 2 * size.items;
    let said = wrong(h100::blocks, build, &launch, size);
    assert!(
        said.as_ref()
            .is_err_and(|why| why.contains("told of num_valid_tokens")),
        "{said:?}"
    );
    // The two choices that a plan of ours can have: Qwen3.6's, and DeepSeek's, whose warps take two
    // rows.
    assert_eq!(
        [(256, 2), (64, 4)].map(|(experts, bytes)| h100::rows_of_a_warp(experts, bytes)),
        [1, 2]
    );
    Ok(())
}

/// **The same of DeepSeek-V4's targets, whether `coral serve` lists them or not**
/// ([`deepseek4::blocks`] beside [`h100::blocks`]), with one layer of each make. Planted: every
/// launch that is right, with a block less in each place that has more than one; and a wrong rule,
/// which takes the table's experts for a block a row. Not asked, as of no target: the plans of the
/// steps that make draft tokens, which count their items otherwise; so the rules of the kernels
/// that only the drafter has are not held against a plan here.
#[test]
fn each_launch_of_deepseek_v4_has_the_blocks_of_its_kernels_formula() -> Result<(), String> {
    let plans = known("h100-deepseek4")?;
    let ask = |rule| ask_all("h100-deepseek4", &plans, code::ALL, LAUNCH_DIGESTS, rule);
    let asked = ask(h100::blocks)?;
    let (mut less, mut kernels) = (0, std::collections::BTreeSet::new());
    for (build, launch, size) in &asked {
        // Any second number is right for the drafter's sum.
        let places = if build.entry.starts_with("v4_picked_sum_") {
            1
        } else {
            launch.grid.len()
        };
        for at in 0..places {
            let mut launch = launch.clone();
            launch.grid[at].linear.constant -= 1;
            let said = wrong(h100::blocks, build, &launch, *size);
            assert!(
                !matches!(said, Ok(None)),
                "{}, {size:?}: a block less in place {at} is taken for right",
                build.entry
            );
            less += 1;
        }
        kernels.insert(build.entry);
    }
    println!(
        "{less} launches of {} builds with a block less, each refused",
        kernels.len()
    );
    let planted: Rule = |build, launch, size| {
        if build.entry.starts_with("v4_table_topk6_") {
            Ok(vec![size.items])
        } else {
            h100::blocks(build, launch, size)
        }
    };
    assert!(ask(planted).is_err(), "a wrong rule is taken for right");
    let of_the_wrong_rule =
        |(build, launch, size): &&Asked| !matches!(wrong(planted, build, launch, *size), Ok(None));
    let said: std::collections::BTreeSet<_> = asked
        .iter()
        .filter(of_the_wrong_rule)
        .map(|a| a.0.entry)
        .collect();
    assert!(said.iter().eq(&["v4_table_topk6_f32_e256"]), "{said:?}");
    Ok(())
}
