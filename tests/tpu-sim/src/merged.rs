//! **A small model over eight ranks with its neighbouring units merged** ([`Merged`]): one program
//! about a layer, for all ranks, where the model itself has one an operator. Files, words, kernels
//! and their arrays are the model's; the plans go through the planner's own merge, and the text of
//! a merged unit is the emitter's.
//!
//! **What declares a merged unit** is the start itself: it joins the declarations of the parts,
//! those of the small table over ranks, and holds the unit's contract to that. This module says
//! only which program the unit has, by the unit's question.
use crate::small::{KeptStore, LlamaInRanks, SmallModel};
use crate::texts::{self, Emitted, CHIPS};
use crate::model::WordsTold;
use coral_kernel_tpu::programs::{question, question_of, PartOfUnit};
use coral_lowering_stablehlo::calls::PinnedCalls;
use coral_lowering_stablehlo::emit;
use coral_lowering_stablehlo::head::program_of;
use coral_lowering_stablehlo::layout::{ArrayAt, BufferArrays, MeshShape};
use coral_plan_schema::binary::Binary;
use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::data::{DeploymentWire, DeviceKindWire, LaunchWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::origin::JoinOriginWire;
use coral_plan_schema::planned::{Placement, PlanPurpose, PlannedDeployment};
use coral_plan_schema::program::ProgramArrayWire;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_planner_lm::merge::{answers_whole, in_programs, merge, Merging};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_server_startup::Application;
use coral_tcb::digest::sha256;
use coral_tpu_sim_root::{ProgramAnswer, ProgramAsked, PutInKernels};
use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;
use std::sync::OnceLock;

/// A small model over ranks whose units can be merged.
pub trait InRanks: SmallModel {
    /// The name of the target with merged units.
    const MERGED: &'static str;
    /// The place of the merged units' texts, one for each model.
    fn merged() -> &'static OnceLock<Vec<Emitted>>;
    /// The same where a step is one program.
    fn whole() -> &'static OnceLock<Vec<Emitted>>;
}

/// How far the units of a model are merged.
pub trait Reach: Send + Sync + 'static {
    /// How far, by what a plan is for.
    fn far(role: &PlanRole) -> Merging;
    /// The place of the texts.
    fn texts<M: InRanks>() -> &'static OnceLock<Vec<Emitted>>;
    /// The plans in the order in which a server gets them: as they were made.
    fn in_order(plans: Plans) -> Plans {
        plans
    }
    /// What the start is told of them, behind the planner's own checks.
    fn said(plans: PlannedDeployment) -> PlannedDeployment {
        plans
    }
}

/// About a layer a program.
pub struct ALayer;

impl Reach for ALayer {
    fn far(_: &PlanRole) -> Merging {
        Merging::ONE_LAYER
    }
    fn texts<M: InRanks>() -> &'static OnceLock<Vec<Emitted>> {
        M::merged()
    }
}

/// **One program for a step in which every row is a request's one token**, and about a layer a
/// program where prompts go in: the setting of the served plans ([`answers_whole`]).
pub struct AnswersWhole;

impl Reach for AnswersWhole {
    fn far(role: &PlanRole) -> Merging {
        answers_whole(role)
    }
    fn texts<M: InRanks>() -> &'static OnceLock<Vec<Emitted>> {
        M::whole()
    }
}

/// **One program for the layers of every step**, prompt steps too: the setting of `tpu-deepseek2`,
/// as far as the units of a step join. A step that takes prompts has the
/// head over the picked rows behind it, since those are not the rows of the step. A model is asked
/// by this or by [`AnswersWhole`]: they have one place for the texts.
pub struct EveryStepWhole;

impl Reach for EveryStepWhole {
    fn far(role: &PlanRole) -> Merging {
        match role {
            PlanRole::Serving(_) => Merging::WholeStep,
            _ => Merging::ONE_LAYER,
        }
    }
    fn texts<M: InRanks>() -> &'static OnceLock<Vec<Emitted>> {
        M::whole()
    }
}

/// Planted: [`AnswersWhole`] with the two plans of each size in each other's place. A server takes
/// the first for any request and the second for steps in which nobody draws, so here one that
/// draws is given to the plan that takes the largest logit.
pub struct GreedyFirst;

impl Reach for GreedyFirst {
    fn far(role: &PlanRole) -> Merging {
        AnswersWhole::far(role)
    }
    fn texts<M: InRanks>() -> &'static OnceLock<Vec<Emitted>> {
        M::whole()
    }
    fn in_order(mut plans: Plans) -> Plans {
        let of = 0..plans.plans.len();
        let steps = |role: &PlanRole| matches!(role, PlanRole::Serving(_) | PlanRole::Using(_));
        let serving = of.filter(|q| steps(&plans.plans[*q].role));
        let serving: Vec<usize> = serving.collect();
        let (sampled, greedy) = serving.split_at(serving.len() / 2);
        assert_eq!(sampled.len(), greedy.len(), "two plans of each size");
        for (a, b) in sampled.iter().zip(greedy) {
            plans.deployment.plans.swap(*a, *b);
            plans.plans.swap(*a, *b);
        }
        plans
    }
}

/// The most requests that a plan with page lists for few of them is said to take where a fault is
/// planted. One more is what the plans for many take, and of two that say the same a scheduler goes
/// by the first.
pub const SAID: u64 = 255;

/// Planted: [`AnswersWhole`], and the role of each plan with prompts for few requests says that it
/// takes [`SAID`].
pub struct FewSaidMany;

impl Reach for FewSaidMany {
    fn far(role: &PlanRole) -> Merging {
        AnswersWhole::far(role)
    }
    fn texts<M: InRanks>() -> &'static OnceLock<Vec<Emitted>> {
        M::whole()
    }
    fn in_order(mut plans: Plans) -> Plans {
        for p in &mut plans.plans {
            if let PlanRole::Serving(b) = &mut p.role {
                if b.requests < 64 && b.tokens > b.requests {
                    b.requests = SAID;
                }
            }
        }
        plans
    }
}

/// Planted: the same behind the planner's check, in what the start and the scheduler are told.
pub struct ManyToFew;

impl Reach for ManyToFew {
    fn far(role: &PlanRole) -> Merging {
        AnswersWhole::far(role)
    }
    fn texts<M: InRanks>() -> &'static OnceLock<Vec<Emitted>> {
        M::whole()
    }
    fn said(mut plans: PlannedDeployment) -> PlannedDeployment {
        for p in &mut plans.uses.plans {
            if let PlanPurpose::Steps(of) = &mut p.purpose {
                if of.requests < 64 && of.steps > of.requests {
                    of.requests = SAID;
                }
            }
        }
        plans
    }
}

static LLAMA: OnceLock<Vec<Emitted>> = OnceLock::new();
static LLAMA_WHOLE: OnceLock<Vec<Emitted>> = OnceLock::new();

impl InRanks for LlamaInRanks {
    const MERGED: &'static str = "tpu-sim-merged-ranks";
    fn merged() -> &'static OnceLock<Vec<Emitted>> {
        &LLAMA
    }
    fn whole() -> &'static OnceLock<Vec<Emitted>> {
        &LLAMA_WHOLE
    }
}

/// The model `M` with its units merged as far as `W` says.
pub struct Merged<M, W = ALayer>(PhantomData<(M, W)>);

/// The small Llama over eight ranks, of merged units.
pub type MergedInRanks = Merged<LlamaInRanks>;

/// The same with one program for each step in which every row is a request's one token.
pub type WholeInRanks = Merged<LlamaInRanks, AnswersWhole>;

/// The digest of the program for a merged unit, by its question. Before the texts are there it is a
/// stand-in, which no text has.
fn program_for<M: InRanks, W: Reach>(asked: &str) -> Option<[u8; 32]> {
    match W::texts::<M>().get() {
        None => Some(texts::stand_in(asked)),
        Some(all) => {
            let of = |p: &&Emitted| p.asked.iter().any(|a| a == asked);
            all.iter().find(of).map(|p| p.sha256)
        }
    }
}

/// What a startup asks of the programs of merged units.
pub struct MergedProgram<M, W>(ProgramAsked, PhantomData<(M, W)>);

impl<M, W> From<ProgramAsked> for MergedProgram<M, W> {
    fn from(asked: ProgramAsked) -> Self {
        MergedProgram(asked, PhantomData)
    }
}

impl<M: InRanks, W: Reach> From<MergedProgram<M, W>> for ProgramAnswer {
    fn from(MergedProgram(asked, _): MergedProgram<M, W>) -> Self {
        let parts = asked.parts.iter().map(|p| PartOfUnit {
            name: &p.name,
            variant: p.row,
            sizes: &p.args,
            wires: &p.wires,
            params: &p.params,
        });
        let asked = question(&parts.collect::<Vec<_>>(), &asked.inner);
        ProgramAnswer {
            digest: program_for::<M, W>(&asked).map(|d| d.to_vec()),
        }
    }
}

/// The launches of the parts as one, as the plans of programs have them.
fn one_call(all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>) -> LaunchWire {
    as_one_launch(all, inside).expect("a merged unit has a launch")
}

/// The digest that unit `unit` launches on the mesh; `None`: a copy, or the host's own work.
fn launched(d: &DeploymentWire, plan: usize, unit: usize) -> Option<&[u8]> {
    let contract = d.plans[plan].units[unit].contract.0 as usize;
    let events = &d.contracts[contract].events;
    let mut launches = events.iter().flat_map(|e| &e.launches);
    let on_the_mesh = |l: &&LaunchWire| {
        let kind = &d.devices[l.device as usize].kind;
        l.peer.is_none() && matches!(kind, DeviceKindWire::Device { .. })
    };
    launches.find(on_the_mesh).map(|l| &l.digest[..])
}

/// The programs of the merged plans, each text once: those of merged units, and those of single
/// kernels that stayed alone.
fn made<M: InRanks, W: Reach>() -> Result<Vec<Emitted>, Vec<String>> {
    let single = texts::all_of::<M>();
    let old = W::in_order(texts::plans::<M>());
    let how = merge(W::in_order(texts::plans::<M>()), &W::far, &one_call);
    let how = how.map_err(|e| vec![format!("no merge: {e:?}")])?.how;
    let now = texts::plans::<Merged<M, W>>();
    let d = &now.deployment;
    let mesh = MeshShape {
        chips: u64::from(CHIPS),
    };
    let mut all: BTreeMap<[u8; 32], Emitted> = BTreeMap::new();
    let mut of: BTreeMap<String, [u8; 32]> = BTreeMap::new();
    let mut wrong = vec![];
    for q in 0..d.plans.len() {
        // A buffer has the arrays that it has in the plan that this one was made of.
        let arrays = texts::buffer_arrays::<M>(&old.deployment, q).map_err(|e| vec![e])?;
        let kept = arrays.arrays.into_iter().filter_map(|a| {
            let buffer = how[q].buffers[a.buffer.0 as usize]?;
            Some(ArrayAt { buffer, ..a })
        });
        let arrays = BufferArrays {
            arrays: kept.collect(),
        };
        let names = texts::table_names::<M>(&old.deployment, q).into_iter();
        let names = names.filter_map(|((buffer, at), name)| {
            Some(((how[q].buffers[buffer.0 as usize]?, at), name))
        });
        let names: BTreeMap<_, _> = names.collect();
        for unit in 0..d.plans[q].units.len() {
            let Some(digest) = launched(d, q, unit) else {
                continue;
            };
            let contract = d.plans[q].units[unit].contract.0 as usize;
            let join = now.origins[contract].as_ref().and_then(|o| o.join.as_ref());
            let Some(join) = join else {
                let alone = single.iter().find(|p| p.sha256[..] == *digest);
                let mut alone = alone.expect("the program of a kernel").clone();
                alone.tables = texts::tables(d, (q, unit), &alone.wire, &names);
                all.insert(alone.sha256, alone);
                continue;
            };
            let asked = question_of(join, d.plans[q].frame.buffers.len() as u64);
            let asked = asked.expect("each buffer at one place");
            let text = match emit(d, q as u64, unit as u64, &arrays, mesh, &M::calls()) {
                Ok(module) => String::from_utf8(module.text()).expect("a text is UTF-8"),
                Err(why) => {
                    wrong.push(format!("plan {q} unit {unit}, {asked}: {why:?}"));
                    continue;
                }
            };
            let sha256 = sha256(text.as_bytes());
            if *of.entry(asked.clone()).or_insert(sha256) != sha256 {
                wrong.push(format!("plan {q} unit {unit}, {asked}: two texts"));
            }
            let hex: String = sha256[..6].iter().map(|b| format!("{b:02x}")).collect();
            let wire = program_of(&text, sha256).expect("its own head");
            let copies = texts::copies(d, q, unit, &wire);
            let one = all.entry(sha256).or_insert_with(|| Emitted {
                name: format!("merged_{hex}").leak(),
                tables: texts::tables(d, (q, unit), &wire, &names),
                wire,
                copies: copies.clone(),
                text,
                sha256,
                asked: vec![],
            });
            if !one.asked.contains(&asked) {
                one.asked.push(asked);
            }
            one.copies.retain(|at| copies.contains(at));
        }
    }
    let mut all: Vec<Emitted> = all.into_values().collect();
    all.sort_by_key(|p| p.name);
    if wrong.is_empty() {
        Ok(all)
    } else {
        Err(wrong)
    }
}

impl<M: InRanks, W: Reach> SmallModel for Merged<M, W> {
    type Kernels = PutInKernels<M::Kernels, MergedProgram<M, W>>;

    const NAME: &'static str = M::MERGED;
    const PROGRAMS: &'static [&'static [&'static Binary]] = M::PROGRAMS;
    const PAGES: u64 = M::PAGES;
    const WINDOW: Option<(u64, u32)> = M::WINDOW;
    const WINDOWS: usize = M::WINDOWS;
    const PAGE_ROWS: u64 = M::PAGE_ROWS;
    const SLOTS: u64 = M::SLOTS;
    const STATES: Option<u64> = M::STATES;
    const IN_FLIGHT: Option<u32> = M::IN_FLIGHT;
    const RANKS: usize = M::RANKS;
    const NEVER_ALONE: &'static [&'static str] = M::NEVER_ALONE;

    fn served() -> Application {
        M::served()
    }
    fn config() -> &'static str {
        M::config()
    }
    fn family() -> &'static dyn TokenFamily {
        M::family()
    }
    fn model() -> TokenModel {
        M::model()
    }
    fn catalog() -> KernelCatalogWire {
        M::catalog()
    }
    fn checkpoint() -> Vec<u8> {
        M::checkpoint()
    }
    fn files() -> Vec<(&'static str, Vec<u8>)> {
        M::files()
    }
    fn arrays(b: &Binary) -> Vec<ProgramArrayWire> {
        M::arrays(b)
    }
    fn calls() -> PinnedCalls {
        M::calls()
    }
    fn said(plans: PlannedDeployment) -> PlannedDeployment {
        W::said(plans)
    }
    fn stores() -> Vec<KeptStore> {
        M::stores()
    }
    fn plans_at(
        model: &TokenModel,
        catalog: &KernelCatalogWire,
        at: &Placement,
    ) -> Result<Plans, String> {
        let digest =
            |join: &JoinOriginWire, buffers| program_for::<M, W>(&question_of(join, buffers)?);
        in_programs(
            W::in_order(M::plans_at(model, catalog, at)?),
            &W::far,
            &digest,
        )
        .map_err(|e| format!("the merge of units: {e:?}"))
    }
    fn made() -> Result<Vec<Emitted>, Vec<String>> {
        made::<M, W>()
    }
    fn emitted() -> &'static OnceLock<Vec<Emitted>> {
        W::texts::<M>()
    }
    fn told(rounds: bool, prompt: &[u32], n: usize) -> WordsTold {
        M::told(rounds, prompt, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texts::all_of;

    /// Of how many kernels each program is. A layer is one program, so a step has fewer than
    /// operators, and a program over ranks still gives every chip as many results as the others.
    #[test]
    fn a_layer_is_one_program_for_all_ranks() {
        let (single, merged) = (all_of::<LlamaInRanks>(), all_of::<MergedInRanks>());
        let parts = |p: &Emitted| p.asked.first().map_or(1, |a| a.split(' ').count() - 1);
        let sizes: Vec<usize> = merged.iter().map(parts).collect();
        println!(
            "{} programs for {} of single kernels, of {sizes:?} kernels",
            merged.len(),
            single.len()
        );
        assert!(!merged.is_empty() && merged.len() < single.len());
        assert!(sizes.iter().any(|n| *n > 8), "a layer in one program");
    }
}
