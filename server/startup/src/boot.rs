//! What a target's value (`Application`) gives the boot order of coral-server-command
//! (`ServeTarget`). It looks for the GPU, reads the model from the pinned checkpoint, builds the
//! plans for the GPUs asked for, checks their placement, reads every file, and hands all of it to
//! the checked startup. Then it starts the session over what opened, which loads the weights, and
//! hands it over to be served.
use crate::config::MOST_IN_FLIGHT;
use crate::drafts;
use crate::files::{bf16_tensor, files_of, files_where, needed, MANIFESTS, OBJECTS};
use crate::host::{
    file_sizes, files_beside_pins, load_fits, pins_fit, NodesMemory, FEWER_HOST_CACHE_PAGES,
};
use crate::inside::Inside;
use crate::placement::host_cache_bytes;
use crate::live::{self, pages_for_scheduler, request_slots, session_config, Batching, Room, REQUESTS};
use crate::uses::{greedy_twins, least_params, sizes, step_size};
use crate::lacking;
use crate::{
    check_chips, check_placement, check_points, load_held, load_takes, points_allowed,
    points_of_plans, value_plans, Application, Files, Listed, LoadTakes, NoSession, OwnHostCache,
    PictureForm, PicturesOf, MultiGpu, UntestedDriverStart, WorldConfig, ALLOW_UNTESTED_DRIVER,
    OUTSIDE,
};
use coral_server_scheduling_policy::{WindowPoolSizing, Window};
use coral_plan_schema::data::DeploymentWire;
use coral_plan_schema::planned::{CopyPages, PagedStore, PlanUses, PlannedDeployment};
use coral_plan_schema::config::{model_for, ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::open::{
    HostCopyQueue, HostCacheSizesWire, FileGroup, NamedFile, OpenConfig, OpenRefusedWire,
    OpenedWith, OtherOperator, SessionConfig, KEPT_VALUES,
};
use coral_plan_schema::read_config::read_config;
use coral_server_worker::{TextDraftsPerStep, AuxInputPlans};
use crate::web::{MOST_HELD, READING_TAKES};
use crate::weights::WeightReader;
use coral_plan_schema::token_step::{one_token_a_step, Fp8WeightCopy, MadeTable, StoreWire, TokenModel};
use coral_server_worker::wire::StatesKept;
use coral_server_command::{
    hex, flag_suffix_hint, HashOf, NotServed, ServeTarget, Options, Pinned, OpenedServer, Say,
    TableFile,
};
use std::path::Path;
use std::time::Instant;

mod memory;
mod options;
mod messages;
mod sizing;
use memory::*;
pub use options::{states_kept, Takes};
use options::*;
use messages::*;
pub use sizing::Sizing;

/// The rotary table's file in the checkpoint directory, made once by `coral pin`.
const ROPE_FILE: &str = "rope.safetensors";

/// The group of files that several GPUs need, each under the name that startup pins it by.
fn group_of_several(several: &MultiGpu, options: &Options<'_>) -> Result<FileGroup, String> {
    let one = |(option, name): &(&str, &str)| {
        let path = needed(options, option)?;
        let bytes =
            std::fs::read(&path).map_err(|e| format!("{option} {}: {e}", path.display()))?;
        Ok(NamedFile {
            name: name.to_string(),
            bytes,
        })
    };
    Ok(FileGroup {
        name: several.name.to_string(),
        files: several
            .files
            .iter()
            .map(one)
            .collect::<Result<_, String>>()?,
    })
}

/// A safetensors file of `tables`, in their order: the header's length, the header padded with
/// spaces to a multiple of 8, the bytes.
fn tensors_file(tables: &[MadeTable]) -> Vec<u8> {
    let mut from = 0;
    let entry = |t: &MadeTable| {
        let (at, to) = (from, from + t.bytes.len());
        from = to;
        let shape = t
            .shape
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        format!(
            r#""{}":{{"dtype":"{}","shape":[{shape}],"data_offsets":[{at},{to}]}}"#,
            t.name, t.dtype
        )
    };
    let mut head = format!(
        "{{{}}}",
        tables.iter().map(entry).collect::<Vec<_>>().join(",")
    )
    .into_bytes();
    head.resize(head.len().next_multiple_of(8), b' ');
    let length = (head.len() as u64).to_le_bytes();
    [&length[..], &head]
        .into_iter()
        .chain(tables.iter().map(|t| &t.bytes[..]))
        .collect::<Vec<_>>()
        .concat()
}

/// The line of a start that says which matrix it takes in FP8 from the file of `coral pin`. Refused
/// before a weight is read: a directory whose pins lack that file, as one that was pinned for a
/// server without it.
fn copy_line(
    target: &str,
    copy: &Fp8WeightCopy,
    pinned: impl Fn(&str) -> bool,
) -> Result<String, String> {
    let Fp8WeightCopy {
        file,
        source: of,
        codes,
        ..
    } = copy;
    if !pinned(file) {
        return Err(format!(
            "{file} is not in the pins: run `coral pin {target}` on this directory once more, which makes it out of {}",
            of.name
        ));
    }
    Ok(format!(
        "{target}: the network beside the model reads {codes}, which is {} in FP8, from {file}",
        of.name
    ))
}

/// What a session is opened, started and served with, as plain data.
pub struct Setup {
    /// What startup takes.
    pub open: OpenConfig,
    /// What the session is started with.
    pub session: SessionConfig,
    /// What the scheduler is told.
    pub batching: Batching,
    /// The places of the host cache.
    pub host_cache_sizes: HostCacheFootprint,
    /// When this start began, which the line of each of its stages counts from.
    pub began: Instant,
    /// Whether the host holds the checkpoint's files beside the first requests too: then their
    /// memory is given back meanwhile, and otherwise before.
    pub files_may_stay: bool,
    /// What the load takes of the host's memory at once, where the card's driver says what it holds
    /// ([`Card::load_holds`](crate::Card::load_holds)). The runtime compares it.
    pub at_once: Option<u64>,
}

/// **What a start takes of the host's memory for the host cache**, for a refusal to say.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostCacheFootprint {
    /// The pages of each store, in the model's order. Empty: no places.
    pub pages: Vec<u64>,
    /// The bytes of all places, those of states too.
    pub bytes: u64,
}

/// The memory for read pictures is that of so many chats, each with as many as one may bring. A
/// chat that finds no room is told to try again.
const PICTURED: u64 = 256;

/// The bytes of the pictures of [`PICTURED`] chats.
fn pictures_held(form: &PictureForm) -> u64 {
    PICTURED
        .saturating_mul(form.most as u64)
        .saturating_mul(form.size.bytes() as u64)
}

/// How many pictures a chat may bring, and the most bytes that those of all chats take while the
/// server runs: of the requests in it ([`pictures_held`]), those that the session remembers behind
/// them, and what the frontend takes to read others meanwhile ([`READING_TAKES`]). Refused: more
/// than the host `has` beside the `stays` bytes that the load pins and the host cache. The load's
/// own go back by then (`PathParts::release_load_staging`), so it asks for more than it needs. The
/// checkpoint's files are given back by then too, unless the host holds them beside all this
/// ([`Setup::files_may_stay`]).
fn pictures_fit(form: &PictureForm, stays: u64, has: u64) -> Result<(usize, u64), String> {
    let bytes = KEPT_VALUES
        .saturating_mul(form.size.bytes() as u64)
        .saturating_add(pictures_held(form))
        .saturating_add(READING_TAKES);
    match bytes.saturating_add(stays) <= has {
        true => Ok((form.most, bytes)),
        false => Err(format!(
            "the pictures of {PICTURED} requests, {KEPT_VALUES} remembered ones and the reading of others take {bytes} bytes of host memory, and the host has {has}, {stays} of them for what the load pins and the host cache"
        )),
    }
}

/// What the scheduler is told of the plans that compute and read the values of a picture, of which
/// each stands for as many tokens as `form` says. As with the plans of tokens, it is not told of a
/// greedy twin by its size.
fn values_of(
    d: &DeploymentWire,
    uses: &PlanUses,
    form: &PictureForm,
    greedy_twins: &[(u32, u32)],
) -> Result<AuxInputPlans, String> {
    let mut of = value_plans(
        d,
        uses,
        u32::try_from(form.tokens_per_picture).map_err(|_| "a picture of too many places")?,
    )?;
    for (_, twin) in greedy_twins {
        of.reader_plan_sizes[*twin as usize] = None;
    }
    Ok(of)
}

impl Application {
    /// **Every option of the target, and what it takes**: the shared ones, the root of each of its
    /// groups, and the files that several GPUs need. A test that starts the target with all of them
    /// reads them here, so a new one is in it.
    pub fn takes(&self) -> Vec<(&'static str, Takes)> {
        let roots = self.roots().into_iter().map(|root| (root, Takes::Path));
        let several = self
            .several()
            .into_iter()
            .flat_map(|s| s.files)
            .map(|(option, _)| (*option, Takes::Path));
        FIRST
            .into_iter()
            .chain(roots)
            .chain(NEXT)
            .chain(several)
            .chain(LAST)
            .collect()
    }

    /// **Those of [`Self::takes`] that one start may be given together, each with its value**: all
    /// but `--host-cache-states`, whose value is refused beside `--host-cache-pages 0`, no
    /// conversation in the host's memory. A test that starts a target with all its options takes
    /// them from here, so an option whose value does not stand beside the others is left out in
    /// this place alone.
    pub fn takes_together(&self) -> Vec<(&'static str, Takes)> {
        self.takes()
            .into_iter()
            .filter(|(name, _)| *name != HOST_CACHE_STATES)
            .collect()
    }

    /// How the start opens on an untested driver, if the operator allows one.
    fn allowed_driver(&self, options: &Options<'_>) -> Option<&UntestedDriverStart> {
        options.get(ALLOW_UNTESTED_DRIVER)?;
        self.card.root.untested_driver.as_ref()
    }

    /// What several GPUs need, for a target that serves on them.
    fn several(&self) -> Option<&MultiGpu> {
        self.card
            .several
            .as_ref()
            .filter(|_| self.config.world.devices > 1)
    }

    /// What the card's driver holds of the load of `plans` in the host's memory, with the server's
    /// own part ([`Card::load_holds`](crate::Card::load_holds)). `None`: the weights go through
    /// pinned memory.
    fn held(
        &self,
        plans: &PlannedDeployment,
        sizing: &[i64],
        gpus: &[u64],
    ) -> Result<Option<u64>, String> {
        let of = |holds| load_held(&plans.deployment, &plans.uses, sizing, gpus, holds);
        self.card.load_holds.map(of).transpose()
    }

    /// Refused, by the target's name: a [`BootConfig`](crate::BootConfig) that no target can run
    /// with.
    fn config_right(&self) -> Result<(), String> {
        if self.config.right_for(&self.card) {
            return Ok(());
        }
        let several = |s: &MultiGpu| {
            format!(
                ", on several GPUs a depth of at most {}",
                s.max_in_flight_batches
            )
        };
        // A card that takes one rank is a GPU, whose target has as many as GPUs.
        let ranks = match self.card.most_ranks {
            0 | 1 => String::new(),
            most => format!(", as many ranks on each device and at most {most}"),
        };
        Err(format!(
            "the target {} is set up wrong: it needs a number of GPUs, no 0 and at most {MOST_IN_FLIGHT} batches in flight{}{}, and has {:?}; it needs at least one \
             decode rule, none twice, and has [{}]; and a step's limit of 1 to 600 s, and has {} s",
            self.name,
            self.card.several.as_ref().map(several).unwrap_or_default(),
            ranks,
            self.config.world,
            self.config.rule_ids().join(", "),
            self.config.step_limit_secs
        ))
    }

    /// The options that name the roots of its groups, each once.
    fn roots(&self) -> Vec<&'static str> {
        let mut roots = vec![];
        for files in [self.card.kernels.manifests]
            .into_iter()
            .chain(self.card.groups.iter().map(|g| g.files))
        {
            match files {
                Files::Listed { root, .. } if !roots.contains(&root) => roots.push(root),
                _ => {}
            }
        }
        roots
    }

    /// The GPUs that `--gpus` names, or the one that is opened when it is not there, and how the
    /// target serves on so many. Refused: a target that is set up wrong, and another number of GPUs
    /// than its own.
    fn asked(&self, options: &Options<'_>) -> Result<(Vec<u32>, &WorldConfig), String> {
        self.config_right()?;
        let list = options.get("--gpus").unwrap_or(GPUS);
        let gpus = ordinals(list)?;
        let world = &self.config.world;
        let several = world.devices > 1;
        let serves = !several || self.card.several.is_some();
        if serves && gpus.len() == world.devices {
            return Ok((gpus, world));
        }
        let on = match (serves, several) {
            (false, _) => "no number of GPUs: its card serves alone, and the target is for several"
                .to_string(),
            (true, false) => "one GPU".to_string(),
            (true, true) => format!("{} GPUs", world.devices),
        };
        Err(format!(
            "--gpus {list}: the {} target serves on {on}",
            self.card.device_noun
        ))
    }

    /// The model `config.json` describes, and a reader of it that nobody has read yet. Refused by
    /// its kind: another one than the target's.
    fn model(&self, json: &[u8]) -> Result<(ConfigReader, TokenModel), String> {
        let source =
            read_config(json).map_err(|e| format!("config.json: byte {}: {}", e.at, e.what))?;
        let found = model_for(&[self.model], &mut source.clone())
            .and_then(|_| self.model.read(source.clone()));
        let model = found.map_err(|e| not_the_targets(e, self.name, self.model.name()))?;
        Ok((source, model))
    }

    /// **Why the target did not open**, for the server to print. A lack of host memory is in words,
    /// as an operator can meet it with a right plan.
    pub fn not_opened(&self, why: &OpenRefusedWire) -> String {
        let device = self.card.device_noun;
        // Where the number comes from, on a card whose driver says what it holds.
        let by = match self.card.load_holds {
            Some(_) => ", which is what its loading takes at once",
            None => "",
        };
        match why {
            OpenRefusedWire::HostMemory { needs, has, largest: _ } => format!(
                "the {device} did not open: the host has too little free memory to load the model: {needs} bytes needed{by}, the checkpoint's own among \
                 them, and {has} bytes were free when the server counted. Free host memory, or raise the limit of its container, and start again"
            ),
            // The device's own words.
            OpenRefusedWire::Device { why } => format!("the {device} did not open: {why}"),
            why => format!("the {device} did not open: {why:?}"),
        }
    }

    /// **What the target opened with**, a line each, for the server to print: the GPUs, and the
    /// SHA-256 that startup computed of the reference model, of each set of files and of each
    /// checkpoint file; then each operator of the opened plans that no node of the model's graph
    /// computes, a line for each id: whether the model has it with other numbers, what the library
    /// says of its error bound
    /// ([`Root::operator_descriptions`](crate::Root::operator_descriptions)) or that nothing states
    /// it, and all its numbers. It takes the value apart with no `..`, so a field that is added is
    /// not forgotten.
    pub fn opened_lines(&self, with: OpenedWith) -> Vec<String> {
        let OpenedWith {
            model,
            weights,
            files,
            devices,
            other_operators,
            copies,
        } = with;
        let mut lines = vec![];
        lines.push(format!(
            "{}: opened GPUs {devices:?} with (SHA-256):",
            self.name
        ));
        let one = |what: &str, digest: [u8; 32]| format!("  {what}: {}", hex(&digest));
        lines.push(one("the reference model", model));
        lines.extend(files.into_iter().map(|g| one(&g.name, g.digest)));
        lines.extend(weights.into_iter().map(|w| one("a checkpoint file", w)));
        for (
            i,
            OtherOperator {
                id, id_in_model, ..
            },
        ) in other_operators.iter().enumerate()
        {
            if other_operators[..i].iter().any(|o| o.id == *id) {
                continue;
            }
            let whose = if *id_in_model {
                "the model's operator with other numbers"
            } else {
                "not the model's operator"
            };
            let said = self
                .card
                .root
                .operator_descriptions
                .iter()
                .find(|(o, _)| o == id)
                .map_or(NO_WORDS, |(_, said)| said);
            // The numbers always: the library's words go by the id alone, and cannot know what
            // numbers a plan gives it.
            let numbers = other_operators
                .iter()
                .filter(|o| o.id == *id)
                .map(|o| format!(" {:?}", o.words));
            lines.push(format!(
                "{id}: {whose}, {said}:{}",
                numbers.collect::<String>()
            ));
        }
        lines.extend(copies_line(copies).map(|l| format!("{}: {l}", self.name)));
        lines
    }

    /// How the model takes pictures by the words of the served rule in `plan`. Refused: they name
    /// none, before a file of the checkpoint is summed; the frontend asks the opened engine the
    /// same.
    fn taken(&self, of: PicturesOf, plan: &DeploymentWire) -> Result<PictureForm, String> {
        let served = plan
            .policy
            .decode
            .iter()
            .filter(|r| self.config.rules.iter().any(|s| s.id == r.id));
        served
            .map(|r| of(&r.attributes))
            .next()
            .flatten()
            .ok_or_else(|| {
                format!(
                    "the {} target takes pictures, and its plans' decode rule names none",
                    self.name
                )
            })
    }

    /// Why there is no session on `gpus`, for the server to print, and whether the devices came to
    /// rest. (`pub` for the test server on the fake GPU.)
    pub fn no_session(
        &self,
        why: NoSession,
        gpus: &[u32],
        host_cache_sizes: &HostCacheFootprint,
    ) -> NotServed {
        match why {
            NoSession::Refused { why, closed } => {
                let why = self.not_opened(&why);
                match closed {
                    Ok(()) => NotServed::Refused(why),
                    Err(fault) => NotServed::NotAtRest(format!(
                        "{why}; and a GPU did not come to rest: {fault:?}"
                    )),
                }
            }
            // Its state is lost, so nobody closed it and nobody knows what its devices do.
            NoSession::Stopped => NotServed::NotAtRest(format!(
                "the {} stopped as it opened",
                self.card.device_noun
            )),
            NoSession::NotStarted { why, closed } => {
                let why = not_started(
                    &why,
                    (self.card.root.constants)().first_gpu,
                    gpus,
                    host_cache_sizes,
                );
                let why = format!(
                    "the {}'s session did not start: {why}",
                    self.card.device_noun
                );
                match closed {
                    Ok(()) => NotServed::Refused(format!("{why}; the GPUs are closed")),
                    Err(fault) => NotServed::NotAtRest(format!(
                        "{why}; and the GPUs did not close: {fault:?}"
                    )),
                }
            }
        }
    }

    /// **All that startup and the session take**: the model of the pinned `config.json`, the plans,
    /// and every file's bytes. Refused: a wrong option, a model no plan can be built for, plans
    /// that do not fit, or a file that cannot be read. Before all that: a target that is set up
    /// wrong, and a number of GPUs that it does not serve on.
    pub fn prepared(
        &self,
        checkpoint: &Pinned,
        options: &Options<'_>,
        say: &mut Say<'_>,
    ) -> Result<Setup, String> {
        let began = Instant::now();
        let (gpus, world) = self.asked(options)?;
        let (name, prefix_cache) = (
            model_name(options, &checkpoint.dir)?,
            prefix_cache(options)?,
        );
        (self.policy)().describe().iter().for_each(|line| say(line));
        say(&coral_server_scheduling_policy::slot_line::describe());
        let prompt_tokens_details = prompt_tokens_details(options.get(DETAILS))?;
        // Every option that a start on one GPU needs is asked for before anything is built.
        let (kernels, objects) = (needed(options, "--kernels")?, needed(options, "--objects")?);
        for root in self.roots() {
            needed(options, root)?;
        }
        let (fixed, sha256) = ((self.card.root.constants)(), self.card.root.sha256);
        let json = checkpoint
            .read_listed("config.json")?
            .ok_or("config.json is not in the pins")?;
        let sizing = self.sizing(&json, options, (self.card.card_memory)())?;
        let shares_windowed_prefixes = shares_windowed_prefixes(
            &sizing.model,
            prefix_cache,
            options.get("--prefix-cache"),
            sizing.window_kept(false)?,
        )?;
        let devices: Vec<_> = (fixed.first_gpu..).take(gpus.len()).collect();
        // Before the plans are built: what refuses the option needs none.
        let own = sizing.own_host_cache();
        let mut asked = sizing.places(own.most)?;
        let ends = |offloads| {
            let ours = world.prompt_ends_offloaded;
            prompt_ends_offloaded(
                options.get(PROMPT_ENDS),
                ours,
                shares_windowed_prefixes,
                offloads,
            )
        };
        ends(!asked.pages.is_empty())?;
        let coded_copies = self.model.coded_copies(sizing.source.clone())?;
        // What the host has, and the memory nodes that pinned memory is taken from: all that stays
        // pinned has to fit there too. A number that Linux does not tell refuses nothing. Asked
        // before the weights take their part of it.
        let (reported, nodes) = ((self.card.host_memory)(), (self.card.nodes_memory)());
        let weights: Vec<_> = checkpoint
            .pins
            .iter()
            .filter(|p| p.0.ends_with(".safetensors"))
            .collect();
        // The longest work of a start that needs no plan goes on beside their building. Files that
        // are not there, or are more than the host has, are not begun: the start is refused for
        // them below.
        let paths = || weights.iter().map(|(name, _)| checkpoint.dir.join(name));
        let begun = file_sizes(paths())
            .is_ok_and(|all| all.iter().sum::<u64>() <= reported.unwrap_or(u64::MAX));
        let begin = || {
            let files = weights.iter().zip(paths());
            WeightReader::begin(
                files.map(|((n, pin), p)| (p, n.clone(), *pin)).collect(),
                checkpoint.drop_page_cache,
            )
        };
        let reader = begun.then(begin);
        let (mut pages, mut plans) = sizing.sized(&asked.pages)?;
        say(&stage_line(self.name, began, "the plans are built"));
        let opening = self
            .several()
            .filter(|_| gpus.len() > 1)
            .map_or(0, |s| s.opening_bytes);
        if options.get(HOST_CACHE_PAGES).is_none() && !asked.pages.is_empty() {
            // The checkpoint's files are missed by name where they are read.
            let files = file_sizes(paths()).unwrap_or_default();
            let sources = &sizing.model.reference.data.weights;
            let takes = load_takes(
                &plans.deployment,
                &plans.uses,
                &load_sizing(&plans)?,
                &devices,
                sources,
                (&[], 0),
            )?;
            let takes = LoadTakes {
                held: self.held(&plans, &load_sizing(&plans)?, &devices)?,
                ..takes
            };
            let nodes: Vec<_> = nodes
                .iter()
                .map(|on| NodesMemory {
                    bytes: for_own_places(on.bytes),
                    ..on.clone()
                })
                .collect();
            let fits = |of: &[u32]| {
                let Some(host) = reported.map(for_own_places) else {
                    return Ok(false);
                };
                let sizes = host_cache_sizes_by_plans(
                    &sizing.places(of)?,
                    &sizing.model,
                    &plans.uses.stores,
                )?;
                let kept = host_cache_bytes(
                    &plans.deployment,
                    &plans.uses,
                    (&sizes.pages, sizes.recurrent_states),
                );
                let Some(kept) = kept else { return Ok(false) };
                let takes = LoadTakes {
                    opening,
                    kept,
                    ..takes
                };
                Ok(load_fits(&files, takes, host).is_ok()
                    && nodes.iter().all(|on| pins_fit(takes, on).is_ok()))
            };
            let found = own_places_that_fit(own, fits)?;
            if found.as_deref() != Some(own.most) {
                say(&format!(
                    "{}: {}",
                    self.name,
                    fewer_own_places(own, found.as_deref())
                ));
            }
            match found {
                Some(of) => asked = sizing.places(&of)?,
                None => {
                    asked = HostCacheSizesWire::default();
                    (pages, plans) = sizing.sized(&[])?;
                }
            }
        }
        if sizing.said_pages.is_none() {
            say(&format!(
                "{}: nobody said a number of pages: {pages} fit into {} bytes of each GPU",
                self.name, sizing.limit_bytes
            ));
        }
        let offloads = !asked.pages.is_empty();
        if has_a_window(&sizing.model) {
            say(&match sizing.window_kept(offloads)?.filter(|_| shares_windowed_prefixes) {
                Some(n) => format!(
                    "prefix cache for sliding-window stores: on, {n} pages beside those of the running requests"
                ),
                None => "prefix cache: off, no request shares a prefix with another".to_string(),
            });
        }
        let prompt_ends_offloaded = ends(offloads)?;
        let Sizing {
            mut model,
            depth,
            limit_bytes,
            library_bytes,
            ..
        } = sizing;
        if prompt_ends_offloaded {
            say("an idle conversation can continue from the end of its last prompt too: the window's pages before it are offloaded to the host with the others");
        }
        let mut host_cache_sizes = host_cache_sizes_by_plans(&asked, &model, &plans.uses.stores)?;
        let uncounted_copies = u32::try_from(asked.max_copies_in_flight).unwrap_or(u32::MAX);
        host_cache_sizes.max_copies_in_flight =
            room_for_copies(&asked, options.get(MAX_COPY_PAGES), pages);
        let pictures = self
            .pictures
            .map(|of| self.taken(of, &plans.deployment))
            .transpose()?;
        say(&format!(
            "{}: {} plans for {} GPUs, {}",
            self.name,
            plans.deployment.plans.len(),
            gpus.len(),
            pages_line(&model, pages, world.page_rows)
        ));
        for (plan, by, all) in points_of_plans(&plans.deployment, &plans.uses) {
            let by: Vec<_> = by
                .iter()
                .rev()
                .map(|(points, facts)| format!("{facts} x {points}"))
                .collect();
            say(&format!(
                "plan {plan} proposes tokens: {all} points a batch on the host, facts x points: {}",
                by.join(", ")
            ));
        }
        if let Some(x) = check_points(&plans.deployment, &plans.uses, points_allowed(&plans.uses))?
        {
            say(&format!(
                "the dearest fact of a draft pass: {} points (plan {}, unit {}, fact {})",
                x.points, x.plan, x.unit, x.fact
            ));
        }
        store_lines(&plans.uses.stores)
            .iter()
            .for_each(|l| say(&format!("{}: {l}", self.name)));
        // Before a file of the target is read, as it needs none. The vendor's runtime files are
        // judged by the pin that startup holds the bytes of each to, not by the list on the disk,
        // which only says where they are.
        let greedy_twins = if (self.policy)().has_greedy_twins() {
            greedy_twins(&plans.uses)?
        } else {
            vec![]
        };
        let mut sizes = sizes(&plans.uses);
        // The scheduler takes a twin in its plan's place alone, and never by its size.
        greedy_twins
            .iter()
            .for_each(|(_, twin)| sizes[*twin as usize] = None);
        let values = pictures
            .map(|p| values_of(&plans.deployment, &plans.uses, &p, &greedy_twins))
            .transpose()?;
        let steps: Vec<_> = (0..plans.uses.plans.len())
            .map(|q| step_size(&plans.uses.plans, q))
            .collect();
        say(&format!(
            "{}: {}",
            self.name,
            coral_plan_schema::steps::set_line(&plans.deployment, &steps, sha256)?
        ));
        let keeps_states = model.stores.iter().any(|s| s.cells.is_some());
        let paged = model.stores.iter().any(|s| s.cells.is_none());
        // Also with `--prefix-cache off`: a plan that is wrong for a cache is refused before
        // somebody switches it on.
        let drafter = drafts::of(&plans.deployment, &plans.uses)?;
        let mut width = live::width(&sizes);
        let text_drafts = text_drafts(
            options.get(TEXT_DRAFTS),
            width,
            drafter.is_some(),
            self.measured.draft_prior,
        )?;
        // Nobody proposes a draft token here, so the rule opens with one step a batch: the next
        // step is made ready while one runs, and a request may be as long as its places.
        if width > 1 && text_drafts.is_none() && drafter.is_none() {
            width = 1;
            one_token_a_step(&mut model.reference.data.decode);
            one_token_a_step(&mut plans.deployment.policy.decode);
            say(&format!(
                "{}: no draft tokens, one token of a request a step",
                self.name
            ));
        }
        match text_drafts {
            Some(TextDraftsPerStep::ByWorth(most, _)) if drafter.is_some() => say(&format!(
                "{}: up to {most} draft tokens a request from its own text behind those of the drafter, and of all of them as many as are worth the longer step by this server's own times",
                self.name
            )),
            Some(TextDraftsPerStep::ByWorth(most, _)) => say(&format!(
                "{}: up to {most} draft tokens a request from its own text, as many as are worth the longer step by this server's own times",
                self.name
            )),
            Some(TextDraftsPerStep::Fixed(most, least)) => say(&format!(
                "{}: {most} draft tokens a request from its own text, behind a match of its last {least} tokens",
                self.name
            )),
            None => {}
        }
        let drafts_from_all_answers = drafts_from_all_answers(
            options.get(DRAFTS_FROM),
            (self.policy)().searches_all_answers(),
            matches!(text_drafts, Some(TextDraftsPerStep::ByWorth(..))) && drafter.is_none(),
        )?;
        if drafts_from_all_answers {
            say(&format!(
                "{}: draft tokens are searched in the answers of all requests too, so an answer's time may tell what another request was told; {DRAFTS_FROM} own ends that",
                self.name
            ));
        }
        let shared = over_pages(prefix_cache, options.get("--prefix-cache"), paged)?;
        if shared != prefix_cache {
            say(&format!(
                "{}: no prefix cache, since the model keeps no pages",
                self.name
            ));
        }
        let active_requests = request_slots(&sizes, fixed.max_requests);
        // The request slot of a copy to the host's memory holds one from the start on, whether a
        // copy is on its way or not.
        let copies = !asked.pages.is_empty();
        let recurrent_states = states_beside(
            world.recurrent_states,
            active_requests,
            live::states_aside(&sizes) + u64::from(copies),
        );
        if shared && keeps_states {
            say(&format!(
                "{}: {}",
                self.name,
                states_line(recurrent_states, active_requests, copies)
            ));
        }
        let shared = beside_states(
            shared,
            options.get("--prefix-cache"),
            keeps_states,
            recurrent_states,
        )?;
        check_host_cache_usable(&asked.pages, shared)?;
        let states_each = states_each(options.get(STATES_EACH), keeps_states)?;
        if shared && keeps_states {
            // Said before the weights are summed; the loop asks the same as it opens.
            let (most, _) = live::piece(model.prompt, &sizes, world.page_rows);
            coral_server_worker::states_each_fits(
                states_each,
                u32::try_from(most).unwrap_or(u32::MAX),
            )?;
        }
        if shared && keeps_states && states_each > 0 {
            say(&format!(
                "{}: a cached sequence keeps one recurrent state in each {states_each} tokens",
                self.name
            ));
        }
        let active_request_token_budget = active_request_token_budget(
            options.get(ACTIVE_TOKEN_BUDGET_OPTION),
            keeps_pages(&model),
        )?;
        running_line(active_request_token_budget, (pages, world.page_rows))
            .iter()
            .for_each(|l| say(&format!("{}: {l}", self.name)));
        let sizing = load_sizing(&plans)?;
        if let Some(several) = self.several().filter(|_| gpus.len() > 1) {
            let room = (several.check_library_capacity)(gpus.len() as u32, &plans.deployment)?;
            room.iter()
                .for_each(|l| say(&format!("{}: {l}", self.name)));
        }
        if library_bytes > 0 {
            say(&format!(
                "{}: beside the plans the collective library takes {library_bytes} bytes of each GPU",
                self.name
            ));
        }
        // A thread for each GPU: the plans of a large model take a second for one.
        let placed = std::thread::scope(|s| {
            let (plans, sizing) = (&plans, &sizing);
            let one = |device| {
                s.spawn(move || {
                    check_placement(&plans.deployment, &plans.uses, sizing, device, limit_bytes)
                })
            };
            let asked: Vec<_> = devices.iter().map(|d| one(*d)).collect();
            asked
                .into_iter()
                .map(|t| {
                    t.join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                })
                .collect::<Vec<_>>()
        });
        for (gpu, placed) in gpus.iter().zip(placed) {
            say(&format!("{}: GPU {gpu}:", self.name));
            placed?.report.iter().for_each(|l| say(l));
        }
        if let Some(chips) = &self.card.chips {
            for device in &devices {
                check_chips(
                    &plans.deployment,
                    &plans.uses,
                    &sizing,
                    *device,
                    chips,
                    depth,
                    &(self.card.root.constants)(),
                )?
                .iter()
                .for_each(|l| say(&format!("{}: {l}", self.name)));
            }
        }
        let manifests = files_of(&self.card.kernels.manifests, &kernels, options)?;
        if let Some(chips) = &self.card.chips {
            let inside = Inside::of(&manifests, depth, &chips.beside)?;
            say(&format!("{}: {}", self.name, inside.line()));
            let less = inside.less_room((self.card.root.constants)(), chips.count);
            for (device, fixed) in less
                .iter()
                .flat_map(|c| devices.iter().map(move |d| (d, c)))
            {
                check_chips(
                    &plans.deployment,
                    &plans.uses,
                    &sizing,
                    *device,
                    chips,
                    depth,
                    fixed,
                )
                .map_err(|why| {
                    format!("{why}, which the programs' code and inner values and the library need")
                })?;
            }
        }
        let wanted = self.card.kernels.objects_of(&plans.deployment, &manifests);
        let group = |name: &str, files| FileGroup {
            name: name.to_string(),
            files,
        };
        let mut files = vec![
            group(MANIFESTS, manifests),
            group(
                OBJECTS,
                files_where(&objects, |name| wanted.contains(name))?,
            ),
        ];
        for g in self.card.groups {
            files.push(group(g.name, files_of(&g.files, &kernels, options)?));
        }
        // One GPU runs no collective, and startup refuses the library with it.
        if let Some(several) = self.several().filter(|_| gpus.len() > 1) {
            files.push(group_of_several(several, options)?);
        }
        // What the host has was asked before the weights were begun, and is compared with all that
        // the load holds.
        say(&match reported {
            Some(bytes) => format!(
                "{}: the host has {bytes} bytes of memory for the load",
                self.name
            ),
            None => format!(
                "{}: Linux does not tell the host's free memory, so it is not checked",
                self.name
            ),
        });
        let host_memory = reported.unwrap_or(u64::MAX);
        for copy in &coded_copies {
            say(&copy_line(self.name, copy, |file| {
                checkpoint.pin(file).is_some()
            })?);
        }
        let files_of_weights = file_sizes(paths())?;
        let takes = load_takes(
            &plans.deployment,
            &plans.uses,
            &sizing,
            &devices,
            &model.reference.data.weights,
            (&host_cache_sizes.pages, host_cache_sizes.recurrent_states),
        )?;
        let held = self.held(&plans, &sizing, &devices)?;
        let takes = LoadTakes {
            opening,
            held,
            ..takes
        };
        // What the runtime compares too, in place of its own sum of the load plan.
        let at_once = takes.at_once(&files_of_weights)?;
        if let Some(bytes) = at_once {
            say(&at_once_line(self.name, bytes));
        }
        nodes.iter().for_each(|on| {
            say(&format!(
                "{}: memory nodes {:?}, where pinned memory goes, have {} bytes, free or in cached files, for what the start pins",
                self.name, on.nodes, on.bytes
            ));
        });
        // What the pictures of the chats leave of the host's memory, and whether it holds them, all
        // that is pinned and the checkpoint's files at once.
        let (mut left, mut files_may_stay) = (u64::MAX, true);
        if let Some(form) = pictures {
            // What is pinned is pinned once, at startup, and has to fit twice. While the weights
            // are loaded it lies beside the checkpoint's files: `load_fits` leaves it the rest. The
            // files are given back before a request is served, unless there is room for all at
            // once. From then on it lies beside the pictures: they leave it `host_memory - bytes`.
            let pinned = takes.pinned().unwrap_or(u64::MAX);
            let (most, bytes) = pictures_fit(&form, pinned, host_memory)?;
            left = host_memory - bytes;
            let held = files_of_weights
                .iter()
                .fold(pinned, |sum, n| sum.saturating_add(*n));
            files_may_stay = held <= left;
            say(&format!(
                "{}: a request may have {most} images, and those of all requests, with the reading of others, take at most {bytes} bytes of the host's memory",
                self.name
            ));
        }
        // Before the checkpoint is summed: startup finds such a launch only once it has hashed the
        // weights. A host too small for the load says it too, so that any host can be asked.
        let lacking = self
            .card
            .kernels
            .kernels_not_in(&plans.deployment, &devices, &files);
        let (n, all) = (lacking.len(), lacking.join("; "));
        let lacks = (n > 0)
            .then(|| format!("kernels that the plans launch and no file brings ({n}): {all}"));
        let fits = load_fits(&files_of_weights, takes, host_memory).and_then(|host| {
            nodes
                .iter()
                .try_for_each(|on| pins_fit(takes, on))
                .map(|()| host)
        });
        let host = fits
            .map_err(|why| lacks.iter().fold(why, |why, l| format!("{why}; and {l}")))?
            .min(left);
        nodes
            .iter()
            .filter_map(|on| files_beside_pins(&files_of_weights, takes, on, &on.others()))
            .for_each(|l| say(&format!("{}: {l}", self.name)));
        if let Some(lacks) = lacks {
            return Err(lacks);
        }
        let offload_free_divisor = options.get(OFFLOAD_FREE_DIVISOR).unwrap_or(ROOM);
        let offload_free_divisor: u32 = offload_free_divisor.parse().map_err(|_| {
            format!("{OFFLOAD_FREE_DIVISOR} {offload_free_divisor}: one part in how many, or 0")
        })?;
        let room = Room {
            slots: fixed.max_requests,
            host,
            depth,
            side_by_side_tokens: self.measured.side_by_side_tokens,
        };
        if copies {
            say(&host_cache_line(&plans.uses.stores, &host_cache_sizes));
            if let Some(line) = fewer_places_line(&plans.uses.stores, &host_cache_sizes) {
                say(&format!("{}: {line}", self.name));
            }
            if !self.card.host_copies_seen {
                say(&format!("{}: {NOT_SEEN}", self.name));
            }
        }
        let session = session_config(
            &plans.deployment,
            &plans.uses,
            &model,
            &room,
            &name,
            &checkpoint.digest,
            host_cache_sizes,
        )?;
        let feeds = plans
            .deployment
            .policy
            .ops
            .iter()
            .any(|o| o.id == coral_plan_schema::token_step::ops::FEED_TOKEN);
        let of = lacking::StepNeeds {
            feeds,
            drafts: drafter.is_some() || width > 1,
            several: gpus.len() > 1,
        };
        let session = lacking::with_request_slots(session, active_requests, of)?;
        if depth > 1 {
            say(&format!(
                "{}: at most {depth} batches are in flight at once",
                self.name
            ));
        }
        say(&format!(
            "{}: {active_requests} requests run at once, and the others wait; the block table has {} lists",
            self.name, fixed.max_requests
        ));
        let batching = Batching {
            sizes,
            greedy_twins,
            width,
            pages: pages_for_scheduler(&session, pages, active_requests, world.page_rows),
            prefix_cache: shared,
            shares_windowed_prefixes: shared && shares_windowed_prefixes,
            keeps_states,
            // Those beside the requests that run at once, and the ones of these.
            places: if recurrent_states > 0 {
                recurrent_states + active_requests
            } else {
                0
            },
            states_kept: states_kept(states_each, prompt_ends_offloaded),
            offload_free_divisor,
            copies_have_own_queue: false,
            uncounted_copies,
            active_request_token_budget,
            policy: self.policy,
            initial_copy_pacing: self.measured.initial_copy_pacing,
            requests: REQUESTS,
            max_held: pictures.map_or(MOST_HELD, |form| {
                MOST_HELD
                    .saturating_add(usize::try_from(pictures_held(&form)).unwrap_or(usize::MAX))
            }),
            prompt_tokens_details,
            page_rows: world.page_rows,
            slots: active_requests,
            depth,
            rules: self.config.rules,
            pictures: self.pictures,
            prompt: model.prompt,
            sha256,
            drafter,
            text_drafts,
            drafts_from_all_answers,
            values,
            // Known once the devices are open.
            untested_driver: None,
        };
        let open = OpenConfig {
            model: model.reference.data,
            plan: plans.deployment,
            declaration_origins: plans.origins,
            load_plan: plans.uses.load_plan,
            // One token an entry.
            input_token_shape: vec![],
            argument_places: vec![],
            files,
            host_memory_bytes: host_memory,
            step_limit_secs: self.config.step_limit_secs,
            weights: reader.unwrap_or_else(begin).read()?,
            devices: gpus,
            checkpoint_check_threads: std::thread::available_parallelism()
                .map_or(1, |n| n.get() as u64),
        };
        say(&stage_line(self.name, began, "the weight files are read"));
        say(&format!(
            "{}: files read: {}; weights {}",
            self.name,
            open.files
                .iter()
                .map(|g| format!("{} {}", g.name, g.files.len()))
                .collect::<Vec<_>>()
                .join(", "),
            open.weights.len(),
        ));
        Ok(Setup {
            files_may_stay,
            at_once,
            open,
            session,
            batching,
            host_cache_sizes: HostCacheFootprint {
                pages: asked.pages,
                bytes: takes.kept,
            },
            began,
        })
    }
}

impl ServeTarget for Application {
    fn name(&self) -> &'static str {
        self.name
    }

    fn stand_ins(&self) -> &'static [&'static str] {
        self.stand_ins
    }

    /// Those of [`BootConfig::rules`](crate::BootConfig::rules), one of which is served.
    fn rules(&self) -> Vec<&'static str> {
        self.config.rule_ids()
    }

    fn options(&self) -> Vec<&'static str> {
        self.takes().into_iter().map(|(name, _)| name).collect()
    }

    fn flags(&self) -> Vec<&'static str> {
        self.card
            .root
            .untested_driver
            .iter()
            .map(|_| ALLOW_UNTESTED_DRIVER)
            .collect()
    }

    fn first_line(&self, options: &Options<'_>) -> Result<Option<String>, String> {
        let Some(allowed) = self.allowed_driver(options) else {
            return Ok(None);
        };
        Ok(Some(match (allowed.unlisted)()? {
            Some(version) => format!(
                "{}: THIS RUN IS OUTSIDE CORAL'S GUARANTEE: {OUTSIDE}. Driver {version} is none of the builds that this server was tested on, and {ALLOW_UNTESTED_DRIVER} was given",
                self.name
            ),
            None => format!(
                "{}: the driver is a tested build, so {ALLOW_UNTESTED_DRIVER} changes nothing",
                self.name
            ),
        }))
    }

    fn switches(&self) -> Vec<String> {
        live::switches()
    }

    fn find_device(&self, options: &Options<'_>, say: &mut Say<'_>) -> Result<(), String> {
        // Before the first sum, which is that of the pins file.
        crate::processor::runs_here((self.card.root.built_for_avx2)())?;
        let (asked, _) = self.asked(options)?;
        (self.card.root.look_first)(
            u32::try_from(asked.len()).map_err(|_| "--gpus: too many GPUs")?,
        )?;
        // A GPU that is there and of another kind is refused by startup, after the checkpoint was
        // read.
        let Listed { own, all } = (self.card.gpus)()?;
        if let Some(gpu) = asked.into_iter().find(|gpu| *gpu as usize >= all) {
            return Err(format!(
                "--gpus: there is no GPU {gpu}: the driver lists {all}, numbered from 0"
            ));
        }
        say(&format!(
            "{}: the driver lists {own} {}",
            self.name, self.card.device_noun
        ));
        Ok(())
    }

    fn sha256(&self) -> HashOf {
        self.card.root.sha256
    }

    fn file_digest(&self) -> HashOf {
        self.card.root.file_digest
    }

    fn tables(&self, dir: &Path) -> Result<Vec<TableFile>, String> {
        crate::processor::runs_here((self.card.root.built_for_avx2)())?;
        let json =
            std::fs::read(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?;
        let (source, _) = self.model(&json)?;
        let bytes = tensors_file(&self.model.tables(source.clone())?);
        let mut files = vec![TableFile {
            name: ROPE_FILE.to_string(),
            bytes,
        }];
        for copy in self.model.coded_copies(source)? {
            let made = self.model.coded(&copy, &bf16_tensor(dir, &copy.source)?)?;
            files.push(TableFile {
                name: copy.file.to_string(),
                bytes: tensors_file(&made),
            });
        }
        Ok(files)
    }

    fn open(
        &self,
        checkpoint: &Pinned,
        options: &Options<'_>,
        say: &mut Say<'_>,
    ) -> Result<Box<dyn OpenedServer>, NotServed> {
        let Setup {
            open,
            session,
            mut batching,
            host_cache_sizes,
            began,
            files_may_stay,
            at_once,
        } = self.prepared(checkpoint, options, say)?;
        let gpus = open.devices.clone();
        let (passes, most) = (batching.drafter.is_some(), options.get(MAX_COPY_PAGES));
        let allowed = self.allowed_driver(options);
        let mut on_opened = |with: OpenedWith| {
            let what = "the weights are summed, the plans checked and the GPUs open";
            say(&stage_line(self.name, began, what));
            batching.copies_have_own_queue = with.copies == HostCopyQueue::Own;
            let beside = copies_beside_passes(with.copies, passes, most)
                .map(|l| format!("{}: {l}", self.name));
            let untested = allowed.and_then(|a| (a.opened)());
            self.opened_lines(with)
                .iter()
                .chain(&beside)
                .chain(
                    &untested
                        .iter()
                        .flat_map(|u| u.lines(self.name, self.card.device_noun))
                        .collect::<Vec<_>>(),
                )
                .for_each(|l| say(l));
            batching.untested_driver = untested.map(|u| u.version);
        };
        let open_root = allowed.map_or(self.card.root.open, |a| a.open);
        let loaded = open_root(open, session, at_once, &mut on_opened)
            .map_err(|why| self.no_session(why, &gpus, &host_cache_sizes))?;
        let what = "the memory is taken, the graphs are recorded and the weights are on the GPUs";
        say(&stage_line(self.name, began, what));
        say(&format!("{}: the weights are loaded", self.name));
        let loaded = if files_may_stay {
            loaded
        } else {
            loaded.without_files()
        };
        loaded.serve(batching, &mut |name| checkpoint.read_listed(name))
    }
}

#[cfg(test)]
mod tests;
