//! **What every target's own plans are asked** ([`ask`]), for the programs `written_llama`,
//! `written_gemma3`, `written_deepseek`, `written_qwen36` and `written_qwen36_fp8`: each has the
//! targets of its model ([`Asked`]) and a test for each of them on each number of GPUs
//! ([`asked!`]), which asks all its questions side by side. An edit of one program counts its own
//! model's tests alone.
//!
//! **Whoever edits this file runs all five by hand**: the pre-merge check counts no test as edited
//! by a module, so it asks what it has time for and leaves the rest to main.
#[path = "planner_of_any.rs"]
mod planner_of;

use planner_of::planner_of;
use crate::copy_plans::offload_plans_of;
use crate::verified_parts::{by_class, verified_check_by_check, verified_in};
use crate::{own_queue, reserved_pages, written};
use coral_cli::{DEEPSEEK2_ON_TPU, GEMMA_ON_TPU, LLAMA_ON_TPU_V6E};
use coral_decode_rules::token::rule::token_links_exec;
use coral_runtime_table_checks::frame_names::kind::names_batched_requests_x;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_table_checks::staged_facts::kept_block::kept::BlockColumns;
use coral_runtime_table_checks::staged_facts::kept_block::step::late_input;
use coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter;
use coral_planner_lm::plan::{add_moves, MoveError, PlanRole, Plans};
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::plugin::codec::CodecList;
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_server_startup::Application;
use coral_test_plans::start::{check_points, points_allowed, started};
use coral_test_plans::config;
use coral_test_plans::read::{checked, ReadPlans};
use std::borrow::Cow;

/// A target with what the root of its server opens a session with.
pub struct Asked {
    /// The target.
    pub target: &'static Application,
    /// Its model's published `config.json`, or that model with fewer layers.
    pub text: fn() -> Result<Cow<'static, str>, String>,
    /// Whether a plan's records are written in place, for its library ([`asks`]).
    pub writes: Asks,
    /// Verified startup's own checks, for its library and its step rule (`opens::refusals`).
    pub startup: Startup,
    /// Whether its chats can rest in the host's memory, for its library ([`rests`]).
    pub rests: Rests,
}

/// Verified startup's own checks of the plans, each that refuses with what it says.
pub type Startup = fn(&ReadPlans, &DeploymentData) -> Result<Vec<String>, String>;

/// [`rests`] for one library.
pub type Rests = fn(&Application, &str, &mut Plans) -> Result<String, String>;

/// `asked_of!(LmLibrary, LmCodecs, LmRule, &MI210, EIGHT_B)`: the target, over the model of the
/// text (`cut()?` for a text that can fail to be made), with the library, the codecs and the step
/// rule that its root opens a session with.
macro_rules! asked_of {
    ($library:ty, $codecs:ty, $rule:ty, $target:expr, $text:expr) => {
        $crate::asks::Asked {
            target: $target,
            text: || Ok(std::borrow::Cow::from($text)),
            writes: $crate::asks::asks::<$library, $codecs>,
            startup: $crate::opens::refusals::<$library, $rule, _>,
            rests: $crate::asks::rests::<$library>,
        }
    };
}

/// A test for each target and number of GPUs of `$targets`, and one that none is left out. Each row
/// ends in **whether its chats can rest in the host's memory** ([`rests`]): `verify_plan` takes its
/// plans with those that copy, out and back, in the sizes that a start builds, and a session finds
/// the plans of a transfer among them. Gemma 3 has such plans for each of its two stores of pages.
/// Qwen3.6 with draft tokens has them too: the piece of a page that only the draft model uses stays
/// on the card, and no plan copies it. That a start asks for places on one GPU alone is a rule of
/// the option, not of these plans.
///
/// `every_target_is_asked` (`written_targets.rs`) reads the rows of each program, so a row is one
/// line.
macro_rules! asked {
    ($targets:expr; $($test:ident: $name:literal, $gpus:literal, $chats:expr;)*) => {
        $(#[test]
        fn $test() -> Result<(), String> {
            $crate::asks::ask($targets, $name, $gpus, $chats)
        })*
        /// **Each number of GPUs that a target here has an entry for has a test.**
        #[test]
        fn every_number_of_gpus_is_asked() {
            let all: Vec<(&str, usize)> =
                $targets.iter().map(|t| (t.target.name, t.target.config.world.devices)).collect();
            assert_eq!([$(($name, $gpus)),*], all[..], "the tests of `asked!` on the left, the targets' own entries on the right");
        }
    };
}

/// Pages of one store, out in three sizes.
#[allow(dead_code, reason = "a model without such a store")]
pub const PAGES: &str = "([1, 8, 32], true, None)";
/// Pages of two stores.
#[allow(dead_code, reason = "a model without such a store")]
pub const TWO_STORES: &str = "([1, 8, 32, 1, 8, 32], true, None)";
/// Pages, and a state both ways.
#[allow(dead_code, reason = "a model without such a store")]
pub const STATES: &str = "([1, 8, 32], true, Some(true))";

/// What a plan is asked: whether it opens, and whether its block has a column for each word; and
/// why its records cannot be opened before the tokens of the step before are there, if they cannot.
pub type Answer = (Vec<String>, Option<&'static str>);

/// The [`Answer`] of each of these plans.
pub type Asks = fn(&ReadPlans, &[usize]) -> Result<Vec<Answer>, String>;

/// **The targets whose records are not made ahead of the tokens**, each with the reason, which
/// every plan of it has. The plans of `tpu-v6e`, `tpu-gemma3` and `tpu-deepseek2`
/// can take a token on the chips, and a record of such a plan has no column for
/// one that comes late.
const NOT_AHEAD: &[(&Application, &str)] = &[
    (&LLAMA_ON_TPU_V6E, "it takes words on the GPU"),
    (&GEMMA_ON_TPU, "it takes words on the GPU"),
    (&DEEPSEEK2_ON_TPU, "it takes words on the GPU"),
];

/// Why the records of each plan of `asked` in `p` are not written in place by the writer's theorem
/// (nothing where they are), and why they cannot be opened before the words of the step before are
/// there, if they cannot.
pub fn asks<L: SessionLibrary, C: CodecList>(
    p: &ReadPlans,
    asked: &[usize],
) -> Result<Vec<Answer>, String> {
    let all = timed("what all plans share", || {
        written::of_all_plans::<L>(&p.deployment)
    })?;
    asked.iter().map(|q| answer::<L, C>(p, *q, &all)).collect()
}

fn answer<L: SessionLibrary, C: CodecList>(
    p: &ReadPlans,
    q: usize,
    all: &written::OfAllPlans,
) -> Result<Answer, String> {
    let (_, _, writer, theorem) = written::theorem_by::<L, C>(&p.deployment, q, all)?;
    let told = |e| format!("does not open: {}", written::told(&p.deployment, q, &e));
    let refused = if matches!(p.plans[q].role, PlanRole::Using(_)) {
        // The tables of values and of groups have no law: what a contract asks of them is worked
        // out on each block of such a plan, and on none of a plan of words alone.
        match theorem {
            Ok((w, _)) if w.asked.is_empty() => {
                Some("no fact of it is worked out on its blocks".to_string())
            }
            Ok(_) => None,
            Err(e) => Some(told(e)),
        }
    } else {
        theorem.and_then(written::by_laws_alone).err().map(told)
    };
    let bare = written::has_no_columns(&writer);
    Ok((
        refused.into_iter().chain(bare).collect(),
        not_ahead(&p.deployment, &writer),
    ))
}

/// Why a record of the plan that `w` writes cannot be opened before its words are there: by the
/// words of verified startup, `late_input` and `BlockColumns::take_late`.
fn not_ahead(d: &DeploymentData, w: &PlanBlockWriter) -> Option<&'static str> {
    if w.feed_plan.is_some() {
        return Some("it takes words on the GPU");
    }
    let links = token_links_exec(&d.policy.decode[0].attributes);
    let Some(x) = late_input(w, links.fed.then_some(links.input_node)) else {
        return Some("nobody feeds the word");
    };
    let taken = BlockColumns::open(w).is_some_and(|mut c| c.take_late(x));
    (!taken).then_some("its words have no table of their own")
}

/// The plans of `target`, as a start without options builds them
/// ([`coral_test_plans::start::started`]).
pub fn plans(target: &Application, text: &str) -> Result<Plans, String> {
    started(target, planner_of(target)?, text).map(|s| s.plans)
}

/// What a target on one number of GPUs answers: a line for each plan that serves, and those lines
/// that name a fault.
struct Said {
    lines: Vec<String>,
    faults: Vec<String>,
}

fn said(target: &Application, p: &ReadPlans, asks: Asks) -> Result<Said, String> {
    let name = format!("{} on {}", target.name, target.config.world.devices);
    let mut out = Said {
        lines: vec![],
        faults: vec![],
    };
    let named = NOT_AHEAD
        .iter()
        .find(|(t, _)| t.name == target.name)
        .map(|(_, why)| *why);
    let serves = |q: &usize| matches!(p.plans[*q].role, PlanRole::Serving(_) | PlanRole::Using(_));
    let all: Vec<usize> = (0..p.plans.len()).filter(serves).collect();
    let answers = asks(p, &all).map_err(|e| format!("{name}: {e}"))?;
    for (q, (why, late)) in all.into_iter().zip(answers) {
        let plan = &p.plans[q];
        let (PlanRole::Serving(c) | PlanRole::Using(c)) = &plan.role else {
            continue;
        };
        let of = format!(
            "{name}, plan {q}, {} requests and {} rows",
            c.requests, c.tokens
        );
        // A record in which some step uses a value has its words in a second table too, which the
        // words of the step before are not written into: it is not made ahead of them.
        if late != named && matches!(plan.role, PlanRole::Serving(_)) {
            out.faults.push(format!(
                "{of}: made ahead of the words, by the plan: {late:?}; by NOT_AHEAD: {named:?}"
            ));
        }
        let ahead = late.map_or("ahead of its words".to_string(), |why| {
            format!("behind them, since {why}")
        });
        out.lines.push(format!(
            "{of}: {}, {ahead}",
            if why.is_empty() {
                "written in place"
            } else {
                "NOT"
            }
        ));
        out.faults
            .extend(why.into_iter().map(|w| format!("{of}: {w}")));
    }
    if out.lines.is_empty() {
        out.faults.push(format!("{name}: no plan serves"));
    }
    Ok(out)
}

/// **Each plan of the target that serves a record is written in place by the writer's theorem**,
/// and its records can be made ahead of the tokens of the step before, but for the targets that
/// `NOT_AHEAD` names. The faults are named plan by plan.
fn written_in_place(target: &Application, p: &ReadPlans, asks: Asks) -> Result<(), String> {
    let Said { lines, faults } = said(target, p, asks)?;
    println!("{}", lines.join("\n"));
    let told = || {
        format!(
            "{} of {} plans:\n{}",
            faults.len(),
            lines.len(),
            faults.join("\n")
        )
    };
    faults.is_empty().then_some(()).ok_or_else(told)
}

/// How many plans of `p` copy to the host's memory or back: a start has them for a target with a
/// host cache of its own, and for any other by the option alone.
pub fn copies(p: &Plans) -> usize {
    let is = |r: &PlanRole| matches!(r, PlanRole::MovesPages { .. } | PlanRole::MovesState { .. });
    p.plans.iter().filter(|o| is(&o.role)).count()
}

/// Gives `p` the plans that copy which a start has with the option for such memory, if it has none
/// by the target's own word.
///
/// # Errors
/// No plan can copy its pages.
pub fn copied(p: &mut Plans) -> Result<(), MoveError> {
    if copies(p) == 0 {
        add_moves(p, &[1, 8, 32], &[1])
    } else {
        Ok(())
    }
}

/// Of each plan whose role `is` asks for: whether it names rows of a chat, by which verified
/// startup tells a plan that copies from the load.
pub fn named(p: &Plans, d: &DeploymentData, is: fn(&PlanRole) -> bool) -> Vec<bool> {
    p.plans
        .iter()
        .zip(&d.plans)
        .filter(|(o, _)| is(&o.role))
        .map(|(_, plan)| names_batched_requests_x(plan))
        .collect()
}

/// **What the target's records still evaluate point by point**: nothing where every plan serves,
/// since those are written in place; the facts of the plans that propose tokens, within what the
/// longest step allows.
fn evaluates(target: &Application, p: &Plans) -> Result<(), String> {
    let proposes = p
        .plans
        .iter()
        .filter(|o| matches!(o.role, PlanRole::Proposes { .. }))
        .count();
    let dearest = check_points(p, u64::MAX)?;
    println!("{proposes} plans that propose, their dearest fact {dearest:?}");
    assert_eq!(dearest.is_some(), proposes > 0, "{}", target.name);
    check_points(p, points_allowed(p)).map(|_| ())
}

/// What stands in the way of a chat that rests in the host's memory, or the plans of its transfer
/// as a session picks them: the pages that each takes out, whether the ways back are the builder's,
/// and whether it has states. `p` gets the plans that copy here if it has none, and `verify_plan`
/// must first take all of its plans over the target's own model: check by check for the target with
/// pictures ([`verified_check_by_check`]), by parts for those that guess ([`by_class`]).
pub fn rests<L: ServedLibrary + SessionLibrary>(
    target: &Application,
    text: &str,
    p: &mut Plans,
) -> Result<String, String> {
    if let Err(why) = copied(p) {
        return Ok(format!("no plans: {why:?}"));
    }
    let model = target
        .model
        .read(config(text)?)
        .map_err(|e| format!("{e:?}"))?;
    let d = checked(&p.deployment);
    let model = model_of(model.reference.data);
    // These have the most plans, and all at once they take a minute.
    let verified = if target.pictures.is_some() {
        verified_check_by_check::<L>(&model, &d)
    } else if p
        .plans
        .iter()
        .any(|o| matches!(o.role, PlanRole::Proposes { .. }))
    {
        verified_in::<L>(&model, &d, &by_class(p))
    } else {
        verify_plan::<L>(&model, &d)
            .map(|_| ())
            .map_err(|why| format!("{why:?}"))
    };
    if let Err(why) = verified {
        // `ask` compares this text last, and the start-up checks may end the test before that.
        let said = format!("refused: {why}");
        println!("{}, the plan verifier: {said}", target.name);
        return Ok(said);
    }
    println!(
        "{} on {}: the plan verifier takes all {} plans, {} of them copy",
        target.name,
        target.config.world.devices,
        d.plans.len(),
        copies(p)
    );
    offload_plans_of::<L>(p, &d).map(|t| format!("{t:?}"))
}

/// What `of` gives, and how long it took.
fn timed<T>(what: &str, of: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    let from = std::time::Instant::now();
    let said = of();
    println!("{what}: {:.1} s", from.elapsed().as_secs_f64());
    said
}

/// What the thread `t` gave; its panic is the test's own.
pub fn joined<T>(t: std::thread::ScopedJoinHandle<'_, Result<T, String>>) -> Result<T, String> {
    t.join().unwrap_or_else(|p| std::panic::resume_unwind(p))
}

/// All that target `name` of `targets` is asked on `gpus` GPUs. `chats`: whether its chats can rest
/// in the host's memory.
///
/// # Errors
/// The first question that it does not pass, or a target or a number of GPUs that is not there.
pub fn ask(targets: &[Asked], name: &str, gpus: usize, chats: &str) -> Result<(), String> {
    let Asked {
        target,
        text,
        writes,
        startup,
        rests,
    } = targets
        .iter()
        .find(|t| t.target.name == name && t.target.config.world.devices == gpus)
        .ok_or("no such target on so many GPUs")?;
    let text = &text()?;
    // No question waits for another. The transfers of a chat add the plans that copy, so they have
    // a build of their own; beside them run those that take the plans as they are.
    let said = std::thread::scope(|s| {
        let transfers = s.spawn(|| {
            timed("the trips of a chat", || {
                let mut p = plans(target, text)?;
                rests(target, text, &mut p)
            })
        });
        let p = timed("the plans", || plans(target, text).map(ReadPlans::from))?;
        std::thread::scope(|s| {
            // Each check that verified startup makes of the plans alone, those of auxiliary inputs
            // of requests and of rows that are computed together among them.
            let opens = s.spawn(|| timed("the startup checks", || startup(&p, &p.deployment)));
            timed("the writer", || written_in_place(target, &p, *writes))?;
            assert_eq!(
                copies(&p.built) > 0,
                !target.config.world.host_cache_pages.most.is_empty(),
                "a start has plans that copy exactly for a target with a host cache of its own"
            );
            let names = named(&p.built, &p.deployment, |r| *r == PlanRole::Load);
            assert_eq!(names, [false], "a load plan names rows of a chat");
            evaluates(target, &p.built)?;
            // The plans with pictures among them: they read the text's own pages.
            reserved_pages::sets_nothing_aside(&p);
            assert_eq!(
                joined(opens)?,
                Vec::<String>::new(),
                "startup refuses a plan"
            );
            Ok::<(), String>(())
        })?;
        joined(transfers)
    })?;
    assert_eq!(said, chats, "whether its chats can rest");
    Ok(())
}

/// Why the copies of `target`'s plans on its first entry, with those that copy, stay on the steps'
/// queue.
#[allow(dead_code, reason = "a program that asks no copies' queue")]
pub fn stays<L: SessionLibrary>(target: &Application, text: &str) -> Result<Vec<String>, String> {
    let mut p = plans(target, text)?;
    copied(&mut p).map_err(|why| format!("{why:?}"))?;
    own_queue::kept_from_it::<L>(&p, &checked(&p.deployment))
}
