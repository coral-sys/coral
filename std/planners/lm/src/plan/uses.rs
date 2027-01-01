//! **What the plans of a deployment are for, as a server's start reads it** ([`Plans::uses`]), and
//! the deployment as a start takes it ([`Plans::planned`]). The roles, the homes and the names of
//! tables stay in this crate: what leaves it says what a plan runs for and what a buffer holds.
use super::frame::{Home, PoolUnits};
use super::halves::{plans_on_gpus, Parallelism};
use super::stores::split_store;
use super::{add_moves, check_draft_tokens, check_prompts, PlanOut, PlanRole, Plans, PARAMS};
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::data::{
    ArgWire, AssertWire, ContractWire, DeviceKindWire, OpKindWire, PlanWire, WordKindWire,
};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::planned::{
    fact_buffers, CopyPages, BufferContent, PlanPurpose, PlanUse, PlanUses, Placement,
    PlannedBuffer, PlannedDeployment, StepLimits,
};
use coral_plan_schema::token_step::{
    ProposingPlanLayout, PassTable, PassWords, PassLayout, TokenModel, TokenRule,
};
use std::collections::{BTreeMap, BTreeSet};

/// How a target has a model's plans made: from a reader of its `config.json`, what was read of it,
/// the kernels, and where the plans run.
pub type ModelPlans =
    fn(ConfigReader, &TokenModel, &KernelCatalogWire, &Placement) -> Result<Plans, String>;

/// The plans of any model on one GPU ([`plans_on_gpus`]).
///
/// # Errors
/// The builder's own word.
pub fn on_one_gpu(
    _: ConfigReader,
    m: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    plans_on_gpus(m, &Parallelism::ONE, catalog, at).map_err(|e| format!("plan builder: {e:?}"))
}

/// The device that buffer `b` of `p` lies on.
fn device_of(p: &PlanWire, b: BufferIxWire) -> Option<u64> {
    let b = p.frame.buffers.get(b.0 as usize)?;
    p.frame.allocs.get(b.alloc as usize).map(|a| a.device)
}

/// Whether a step of this plan gives the host an output, as every step behind a prompt does.
fn gives_out(o: &PlanOut) -> bool {
    o.homes.iter().any(|(_, h, _)| matches!(h, Home::Outbox(_)))
}

impl Plans {
    /// These, and behind them the plans that copy pages and states to host memory and back
    /// ([`add_moves`]) if `copies` asks for any.
    ///
    /// # Errors
    /// No plan can copy this model's pages or states.
    pub fn with_copies(mut self, copies: &CopyPages) -> Result<Plans, String> {
        if *copies != CopyPages::default() {
            add_moves(&mut self, &copies.offload, &copies.restore).map_err(|why| {
                format!("no plan offloads and restores this model's pages: {why:?}")
            })?;
        }
        Ok(self)
    }

    /// **The deployment as a server's start takes it**, [`Self::with_copies`].
    ///
    /// # Errors
    /// As [`Self::with_copies`], or [`Self::uses`] refuses.
    pub fn planned(self, copies: &CopyPages) -> Result<PlannedDeployment, String> {
        let this = self.with_copies(copies)?;
        let uses = this.uses()?;
        Ok(PlannedDeployment {
            deployment: this.deployment,
            origins: this.origins,
            uses,
        })
    }

    /// **What each plan is for, what its buffers hold, and the stores of pages.**
    ///
    /// # Errors
    /// - A plan says more draft tokens than it keeps states for ([`check_draft_tokens`]), or that
    ///   it takes input tokens and it takes none ([`check_prompts`]).
    /// - There is no load plan.
    /// - A plan proposes behind a class that no serving plan has, or has a table whose contents are
    ///   not known.
    pub fn uses(&self) -> Result<PlanUses, String> {
        let (d, out) = (&self.deployment, &self.plans);
        let wrong = |e| format!("the plans' records: {e:?}");
        check_draft_tokens(&d.plans, out).map_err(wrong)?;
        check_prompts(&d.plans, &d.contracts, out).map_err(wrong)?;
        let load = out
            .iter()
            .position(|p| p.role == PlanRole::Load)
            .ok_or("the plans have no load plan")?;
        let (named, mut proposing) = (self.named(load), vec![]);
        let first = self.first_ranks();
        let mut plans = vec![];
        for (q, o) in out.iter().enumerate() {
            let purpose = self.purpose(q, o)?;
            if let PlanRole::Proposes { passes, .. } = &o.role {
                let made = draft_plan(q, (&d.plans[q], &d.contracts), o, passes);
                proposing.push(made.map_err(|why| format!("draft plan {q}: {why}"))?);
            }
            let buffers = o
                .homes
                .iter()
                .filter_map(|(rank, h, buffer)| {
                    // One name on one device is one piece of memory, so another rank there has
                    // other names.
                    let beside = device_of(&d.plans[q], *buffer)
                        .and_then(|x| first.get(&x))
                        .is_some_and(|first| first != rank);
                    Some(PlannedBuffer {
                        buffer: *buffer,
                        name: if beside {
                            format!("{h:?} of rank {rank}")
                        } else {
                            format!("{h:?}")
                        },
                        holds: self.holds(h, &named)?,
                        read_later: matches!(o.role, PlanRole::Proposes { .. })
                            && named.served.contains(h),
                    })
                })
                .collect();
            plans.push(PlanUse { purpose, buffers });
        }
        Ok(PlanUses {
            load_plan: load as u64,
            plans,
            stores: self.stores.clone(),
            store_of: self.store_of.clone(),
            proposing: (!proposing.is_empty()).then_some(proposing),
        })
    }

    /// The first rank on each device that is no host.
    fn first_ranks(&self) -> BTreeMap<u64, u64> {
        let d = &self.deployment;
        let mut first: BTreeMap<u64, u64> = BTreeMap::new();
        for (p, o) in d.plans.iter().zip(&self.plans) {
            for (rank, _, b) in &o.homes {
                let on = device_of(p, *b).filter(|x| {
                    let row = d.devices.get(*x as usize);
                    row.is_some_and(|r| matches!(r.kind, DeviceKindWire::Device { .. }))
                });
                if let Some(on) = on {
                    let least = first.entry(on).or_insert(*rank);
                    *least = (*least).min(*rank);
                }
            }
        }
        first
    }

    /// Whether the host gives this plan tokens of a request's input: a client leaf of a stage that
    /// puts nothing out, as the steps before a prompt's last do. A plan of later steps alone, which
    /// find the prompt in the pages, gets none.
    fn takes_in(&self, o: &PlanOut) -> bool {
        let g = &self.deployment.reference_graph;
        let client = |n: &u64| {
            let op = g.nodes.get(*n as usize).map(|n| n.op as usize);
            op.and_then(|op| g.kinds.get(op)) == Some(&OpKindWire::ClientInput)
        };
        let silent = g.stages.iter().filter(|s| s.outputs.is_empty());
        let input: BTreeSet<u64> = silent
            .flat_map(|s| s.nodes.iter().copied())
            .filter(client)
            .collect();
        let inboxes = o.homes.iter().filter_map(|(_, h, _)| match h {
            Home::Inbox(of) => Some(&**of),
            _ => None,
        });
        o.staged
            .iter()
            .map(|(_, h, _, _)| h)
            .chain(inboxes)
            .any(|h| matches!(h, Home::Value(n, _) | Home::Gathered(n) if input.contains(n)))
    }

    /// Refuses plan `q` if its role says more rows or requests than the plan has room for: a
    /// scheduler goes by the role, and a plan with page lists for few requests would get many.
    fn has_room_for(&self, q: usize, b: BatchBucketWire) -> Result<(), String> {
        let params = &self.deployment.plans[q].frame.params;
        let most = |role: &str| {
            let at = PARAMS.iter().position(|r| *r == role)?;
            u64::try_from(params.get(at)?.1).ok()
        };
        let slots = most("slots").unwrap_or(0);
        for (role, said) in [("rows", b.tokens), ("requests", b.requests.min(slots))] {
            if most(role).is_none_or(|most| most < said) {
                return Err(format!(
                    "plan {q} is said to take {said} {role}, and it has room for {}",
                    most(role).unwrap_or(0)
                ));
            }
        }
        Ok(())
    }

    /// When plan `q` runs, and what for.
    fn purpose(&self, q: usize, o: &PlanOut) -> Result<PlanPurpose, String> {
        let limits = |b: &BatchBucketWire| StepLimits {
            requests: b.requests,
            steps: b.tokens,
            takes_silent_steps: o.has_pick_table,
            proposed_tokens: o.draft_tokens,
            takes_prompts: o.takes_prompts && self.takes_in(o),
            takes_answers: gives_out(o),
        };
        if let PlanRole::Serving(b) | PlanRole::Using(b) = &o.role {
            self.has_room_for(q, *b)?;
        }
        Ok(match &o.role {
            PlanRole::Serving(b) => PlanPurpose::Steps(limits(b)),
            PlanRole::Using(b) => PlanPurpose::StepsWithAuxiliaryInput(limits(b)),
            PlanRole::Value(_) => PlanPurpose::MakesAuxiliaryInput,
            PlanRole::Proposes { after_class, .. } => {
                let serves =
                    |o: &PlanOut| matches!(&o.role, PlanRole::Serving(c) if c == after_class);
                let of = self.plans.iter().position(serves).ok_or_else(|| {
                    format!("plan {q} drafts behind {after_class:?}, which no plan serves")
                })?;
                PlanPurpose::RunsAfter(of as u64)
            }
            PlanRole::Load
            | PlanRole::Update { .. }
            | PlanRole::MovesPages { .. }
            | PlanRole::MovesState { .. } => PlanPurpose::BetweenSteps,
        })
    }

    /// What the homes of these plans are, seen over all plans. `load` is the load plan.
    fn named(&self, load: usize) -> Named<'_> {
        let d = &self.deployment;
        let served: BTreeSet<&Home> = self
            .plans
            .iter()
            .filter(|o| matches!(o.role, PlanRole::Serving(_)))
            .flat_map(|o| &o.homes)
            .map(|(_, h, _)| h)
            .filter(|h| matches!(h, Home::Value(..)))
            .collect();
        // The weights: the destinations of the load plan's copies. One that is laid out by input
        // (`Home::ByInput`) is not among them.
        let mut first: BTreeMap<u64, &Home> = BTreeMap::new();
        for (_, h, b) in &self.plans[load].homes {
            first.entry(b.0).or_insert(h);
        }
        let launches = d.plans[load]
            .units
            .iter()
            .flat_map(|u| &d.contracts[u.contract.0 as usize].events)
            .flat_map(|e| &e.launches);
        let weights = launches
            .filter_map(|x| match x.args.get(1) {
                Some(ArgWire::Ptr { buffer, .. }) => first.get(&buffer.0).copied(),
                _ => None,
            })
            .filter(|h| matches!(h, Home::Value(..)))
            .collect();
        // A plan that proposes states no value, so its facts say nothing of what it finds.
        let found = self
            .plans
            .iter()
            .zip(&d.plans)
            .filter(|(o, _)| !matches!(o.role, PlanRole::Proposes { .. }))
            .flat_map(|(o, p)| {
                let named: BTreeSet<u64> =
                    p.entry.iter().flat_map(fact_buffers).map(|b| b.0).collect();
                o.homes
                    .iter()
                    .filter(move |(_, _, b)| named.contains(&b.0))
                    .map(|(_, h, _)| h)
            })
            .collect();
        let proposing = self
            .plans
            .iter()
            .filter(|o| matches!(o.role, PlanRole::Proposes { .. }))
            .flat_map(|o| &o.homes)
            .map(|(_, h, _)| h)
            .filter(|h| served.contains(h))
            .collect();
        Named {
            served,
            weights,
            found,
            proposing,
        }
    }

    /// What a buffer of home `h` holds. `None`: it is of one plan invocation alone, and no one
    /// asks.
    fn holds(&self, h: &Home, named: &Named<'_>) -> Option<BufferContent> {
        let of_store = |name: &str| self.stores.iter().find(|s| s.table == name);
        match h {
            Home::Pool(region) => {
                let r = self.regions.get(*region as usize)?;
                Some(match r.units {
                    PoolUnits::Pages(_) => BufferContent::Pages(r.store),
                    PoolUnits::Fixed(_) => BufferContent::States(r.store),
                })
            }
            Home::Shared(name) if of_store(name).is_some() => {
                of_store(name).map(|s| BufferContent::BlockTable(s.store))
            }
            Home::WholeWeight(node, _) => Some(BufferContent::WholeWeight(*node)),
            Home::Slot(_) => Some(BufferContent::UploadSlot),
            Home::HostCache { .. } => Some(BufferContent::HostCache),
            h if named.weights.contains(h) => Some(BufferContent::Weight),
            h if named.found.contains(h) => Some(BufferContent::Kept),
            Home::Value(..) if named.proposing.contains(h) => Some(BufferContent::Kept),
            _ => None,
        }
    }
}

/// Homes that several plans have.
struct Named<'a> {
    /// The graph values that some serving plan has.
    served: BTreeSet<&'a Home>,
    /// The weights that the load plan copies to a GPU.
    weights: BTreeSet<&'a Home>,
    /// Those that an entry fact of some plan names.
    found: BTreeSet<&'a Home>,
    /// The served ones that a plan that proposes has too.
    proposing: BTreeSet<&'a Home>,
}

/// Draft plan `q`, as the host that writes its passes has to know it. Refused: one whose passes
/// find their cached positions in two stores, since a pass has one number of positions for each
/// request.
fn draft_plan(
    q: usize,
    (plan, contracts): (&PlanWire, &[ContractWire]),
    out: &PlanOut,
    passes: &[PassLayout],
) -> Result<ProposingPlanLayout, String> {
    let stores: BTreeSet<u64> = out
        .staged
        .iter()
        .filter_map(|(_, home, ..)| match home {
            Home::Shared(name) => Some(pass_table(name)),
            _ => None,
        })
        .filter_map(|(role, store, _)| (role == "slots").then_some(store.unwrap_or(0)))
        .collect();
    if stores.len() > 1 {
        return Err(format!(
            "its passes have cached positions in the stores {stores:?}"
        ));
    }
    let table = |(_, home, buffer, at): &(u64, Home, BufferIxWire, u64)| {
        let bound = least((plan, contracts), out, home, *at);
        let (pass, words) = words_of(home, passes, bound)?;
        Ok(PassTable {
            buffer: *buffer,
            at: *at,
            pass: pass as u64,
            words,
        })
    };
    Ok(ProposingPlanLayout {
        plan: q as u64,
        has_pick_table: out.has_pick_table,
        passes: passes.to_vec(),
        tables: out
            .staged
            .iter()
            .map(table)
            .collect::<Result<_, String>>()?,
    })
}

/// What the name of a pass's table says: its role, the store that it is of ([`split_store`]) and
/// the number of its pass, from 1 on.
fn pass_table(name: &str) -> (&str, Option<u64>, &str) {
    let (table, pass) = name.split_once(", pass ").unwrap_or((name, "1"));
    let (role, store) = split_store(table);
    (role, store, pass)
}

/// What the home `h` holds, and for which pass. `bound`: the least that the plan allows for its
/// first word ([`least`]).
fn words_of(
    h: &Home,
    passes: &[PassLayout],
    bound: Option<i64>,
) -> Result<(usize, PassWords), String> {
    let unknown = || format!("nobody knows what goes into {h:?}");
    let leaf = |n: &u64| {
        let is = |w: &PassLayout| {
            [w.token, w.place, w.settings]
                .iter()
                .position(|x| *x == Some(*n))
        };
        passes
            .iter()
            .enumerate()
            .find_map(|(k, w)| Some((k, is(w)?)))
            .ok_or_else(unknown)
    };
    match h {
        Home::Value(n, _) => leaf(n).map(|(k, i)| {
            (
                k,
                [PassWords::Token, PassWords::Place, PassWords::Settings][i],
            )
        }),
        Home::Gathered(n) => match leaf(n)? {
            // Other kinds of pass have rows only for requests that get a draft token, so
            // nothing is picked there.
            (k, i @ 1..) if passes[k].tokens == TokenRule::Every => Ok((
                k,
                if i == 1 {
                    PassWords::PickedPlace
                } else {
                    PassWords::PickedSettings
                },
            )),
            _ => Err(unknown()),
        },
        Home::Shared(name) => {
            let (role, _, pass) = pass_table(name);
            let k = pass
                .parse::<usize>()
                .ok()
                .filter(|k| (1..=passes.len()).contains(k))
                .ok_or_else(unknown)?;
            let what = match role {
                "lens" => PassWords::Lens,
                "starts" => PassWords::Starts,
                "first_row" => PassWords::FirstRow,
                "slots" => PassWords::Slots,
                "pick_rows" => PassWords::PickRows,
                "has" => PassWords::Has,
                "src" => PassWords::Src,
                // How many lanes are in use, for vLLM's kernel of the experts for a few rows. A
                // smaller number gives a wrong sum in silence, so the number comes from the
                // plan.
                "filled" => PassWords::AtLeast(bound.ok_or_else(|| {
                    format!("no fact of the plan says how large {h:?} is at least")
                })?),
                _ => return Err(unknown()),
            };
            Ok((k - 1, what))
        }
        _ => Err(unknown()),
    }
}

/// The least value that the 32-bit word at the start of the table `home` may have, by the facts of
/// the plan's calls that bound that word alone; the largest such bound. The table begins at byte
/// `at` of its block. `None`: no fact bounds it.
fn least(
    (plan, contracts): (&PlanWire, &[ContractWire]),
    out: &PlanOut,
    home: &Home,
    at: u64,
) -> Option<i64> {
    // The kernels read the block on the GPU, where the table lies as it does in the host's.
    let on_gpu = |b: u64| out.homes.iter().any(|(_, h, x)| h == home && x.0 == b);
    let events = plan
        .units
        .iter()
        .filter_map(|u| contracts.get(u.contract.0 as usize))
        .flat_map(|c| &c.events);
    let bound = |f: &AssertWire| {
        let AssertWire::AllHold {
            guards, conclusion, ..
        } = f
        else {
            return None;
        };
        let [(1, w)] = &conclusion.words[..] else {
            return None;
        };
        let alone = guards.is_empty()
            && conclusion.linear.terms.is_empty()
            && conclusion.linear.stride_terms.is_empty()
            && w.index.terms.is_empty()
            && w.index.stride_terms.is_empty();
        let there = w.kind == WordKindWire::I32
            && w.index.constant.checked_mul(4) == i64::try_from(at).ok();
        conclusion
            .linear
            .constant
            .checked_neg()
            .filter(|n| alone && there && on_gpu(w.buffer.0) && *n > 0)
    };
    events
        .flat_map(|e| e.int_pre.iter().chain(&e.int_post))
        .filter_map(bound)
        .max()
}
