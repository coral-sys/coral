//! **A small model for the MI210's kernels**: Llama 3.1 8B's configuration with fewer layers,
//! tokens and feed-forward columns, and the MI210 catalog with the same two widths changed in every
//! entry, so that the checkpoint is 0.2 GB and not 3 GB.
//!
//! The kernels are compiled for a vocabulary of 128,256 and 14,336 feed-forward columns, and the
//! catalog's entries state both as numbers. [`catalog`] states [`VOCAB`] and `FFN` in their place:
//! in what an entry covers, and in the contract it builds. [`matrices`] does the same for the
//! manifest of a matrix product. No kernel has these widths. The fake driver runs none, so
//! no test on it could show that one had. The plan verifier takes nothing from here on trust: it checks the changed contracts
//! against the small model's graph, and the backend checks each call's buffers against the changed matrices.
//!
//! The other widths stay the model's own: the rows of 4096, the heads, the pages, the step classes
//! and the kernels' choice.
//!
//! **A small Gemma 3** ([`GEMMA`]) is the 27B's configuration with two layers, one with a sliding
//! window and one that sees all words, and as few tokens. Its feed-forward columns stay: half of
//! them are as many as the bytes of a row of values, so no number says which of the two it was made
//! from. Its checkpoint is 1.7 GB of zeros.
use coral_fake_driver::small::cut_buffers;
use coral_gemma3_mi210::kernels;
use coral_llama31_mi210::drafter::MI210_DRAFTER;
use coral_test_plans::llama::catalog as served;
use coral_model_gemma3::graph::HALVES;
use coral_planner_lm::plan::halves::{plans_on_gpus_with_steps_kept, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::one_card::StepsKept;
use coral_planner_lm::plan::Plans;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::token_step::TokenModel;
use coral_plan_schema::data::{
    AffineWire, ArgWire, AssertWire, CellWire, ContractWire, FamilyWire, LinearWire, PinWire,
    RegisteredSpecWire, TargetWire, ViewWire,
};
use coral_plan_schema::kernel::{
    KernelBuild, BuiltWire, CoversWire, KernelCatalogWire, NeedOpWire, NeedWire, PartNeedWire,
    WordRuleWire,
};
use coral_plan_schema::select::SelectError;
use std::sync::LazyLock;

/// The small model's tokens and feed-forward columns. Each has a prime that no other number of the
/// plans has (13 and 11), as the served ones do (167 and 7), so a number says which width it was
/// made from. The tokens are as many as the fake pick needs for a token of its own a rank, a row
/// and a step (`pick::STEPS`).
pub const VOCAB: u64 = 3328;
/// The same by a name that a program with a draft head does not take for its own model's.
pub const LLAMA_VOCAB: u64 = VOCAB;
const FFN: u64 = 704;
/// The rows of the small draft head's own head, no more than the small model has tokens; its prime
/// is 17, the served one's 5.
const HEAD: u64 = 2176;

/// The served widths of a model and the small ones in their place.
#[derive(Clone, Copy)]
pub struct Cut {
    served_vocab: u64,
    /// The tokens in their place.
    vocab: u64,
    served_ffn: u64,
    ffn: u64,
    /// The rows of a draft head's own head.
    served_head: u64,
    head: u64,
    /// The primes of the numbers of rows, columns and bytes that a width is taken times.
    times: &'static [u64],
    /// Each tensor of its checkpoint has a file of its own: they are hashed side by side.
    pub apart: bool,
    /// The band table in the pins of its target.
    pub bands: Option<&'static str>,
}

/// Llama 3.1 8B's.
pub const LLAMA: Cut = Cut {
    served_vocab: 128_256,
    vocab: VOCAB,
    served_ffn: 14_336,
    ffn: FFN,
    served_head: 32_000,
    head: HEAD,
    times: &[2, 3],
    apart: false,
    bands: coral_device_mi210::pins::MI210.bands,
};
/// The served widths themselves.
pub const AS_SERVED: Cut = Cut {
    vocab: LLAMA.served_vocab,
    ffn: LLAMA.served_ffn,
    head: LLAMA.served_head,
    apart: true,
    ..LLAMA
};
/// The tokens of the small model that has a draft head. A start refuses a head's plans for a model
/// whose tokens all fit in 16 bits: a number of that width that a launch reads beside the table of
/// tokens could be one of them.
pub const HEAD_VOCAB: u64 = 20 * VOCAB;
/// Llama 3.1 8B's with its draft head.
pub const LLAMA_WITH_HEAD: Cut = LLAMA.of_tokens(HEAD_VOCAB);
/// Gemma 3 27B's, whose rows of 5376 have a 7.
pub const GEMMA: Cut = Cut {
    served_vocab: 262_208,
    vocab: VOCAB,
    served_ffn: 21_504,
    ffn: 21_504,
    // It has no draft head.
    served_head: 32_000,
    head: 32_000,
    times: &[2, 3, 7],
    apart: true,
    bands: coral_device_mi210::pins::MI210.bands,
};

/// The published configuration with `layers` of its 32 layers and the small widths.
///
/// # Errors
/// The configuration says one of the three in other words.
pub fn config(layers: u64) -> Result<String, String> {
    let small = [
        ("num_hidden_layers", 32, layers),
        ("vocab_size", LLAMA.served_vocab, VOCAB),
        ("intermediate_size", LLAMA.served_ffn, FFN),
    ];
    let mut text = coral_test_plans::llama::EIGHT_B.to_string();
    for (key, served, small) in small {
        let from = format!("\"{key}\":{served}");
        if !text.contains(&from) {
            return Err(format!("the configuration does not say {from}"));
        }
        text = text.replace(&from, &format!("\"{key}\":{small}"));
    }
    Ok(text)
}

/// The published configuration with one of its 32 layers, at its own widths.
pub fn one_layer() -> String {
    coral_test_plans::llama::EIGHT_B.replace("\"num_hidden_layers\":32", "\"num_hidden_layers\":1")
}

/// The settings of Llama's draft head beside the small model: its feed-forward columns and the rows
/// of its own head are cut too.
pub fn head_config() -> String {
    format!(r#"{{"intermediate_size":{FFN},"draft_vocab_size":{HEAD},"rms_norm_eps":1e-05}}"#)
}

/// The published configuration of Gemma 3 27B with two layers, the first with a window, and the
/// small vocabulary.
///
/// # Errors
/// The configuration says one of the three in other words.
pub fn gemma_config() -> Result<String, String> {
    let text = coral_test_plans::gemma3_27b::two_layers()?;
    let from = format!("\"vocab_size\": {}", GEMMA.served_vocab);
    match text.matches(&from).count() {
        1 => Ok(text.replace(&from, &format!("\"vocab_size\": {VOCAB}"))),
        n => Err(format!("the configuration says {from} {n} times")),
    }
}

/// [`gemma_config`] with a picture encoder of two layers.
///
/// # Errors
/// As there.
pub fn gemma_picture_config() -> Result<String, String> {
    let text = coral_test_plans::picture_plan::with_layers(2, 2)?;
    Ok(text.replace(
        &format!("\"vocab_size\": {}", GEMMA.served_vocab),
        &format!("\"vocab_size\": {VOCAB}"),
    ))
}

impl Cut {
    /// The tokens of the small model.
    pub const fn tokens(&self) -> u64 {
        self.vocab
    }

    /// The same with another number of tokens in the served one's place, twice a product of
    /// [`VOCAB`]'s primes.
    pub const fn of_tokens(self, vocab: u64) -> Cut {
        Cut { vocab, ..self }
    }

    /// The same for kernels that serve another number of tokens, twice as many as a shard has.
    pub const fn of_served_tokens(self, served_vocab: u64) -> Cut {
        Cut {
            served_vocab,
            ..self
        }
    }

    /// The small widths in what an entry covers.
    pub(super) fn words(&self, covers: &mut CoversWire) {
        for p in &mut covers.ops {
            for w in p.words.iter_mut().chain([&mut p.len]) {
                match w {
                    WordRuleWire::Any => {}
                    WordRuleWire::Is(x) => self.number(x),
                    WordRuleWire::OneOf(xs) => xs.iter_mut().for_each(|x| self.number(x)),
                }
            }
        }
    }

    /// The served number that `x` of the small model stands for.
    fn grown(&self, x: u64) -> u64 {
        match x {
            x if x.is_multiple_of(self.vocab / 2) => x / (self.vocab / 2) * (self.served_vocab / 2),
            x if x.is_multiple_of(self.ffn / 2) => x / (self.ffn / 2) * (self.served_ffn / 2),
            x if x.is_multiple_of(self.head / 2) => x / (self.head / 2) * (self.served_head / 2),
            x => x,
        }
    }

    /// `x` is `half` times a number of rows, columns or bytes: these have no prime but
    /// [`Cut::times`]. A workspace that is a multiple of 7168 by chance has another (43).
    fn made_of(&self, x: u64, half: u64) -> bool {
        let mut times = x / half;
        while let Some(p) = self
            .times
            .iter()
            .find(|p| times > 0 && times.is_multiple_of(**p))
        {
            times /= p;
        }
        x.is_multiple_of(half) && times == 1
    }

    /// The small model's number for `x` of a served contract: a multiple of half a width (a rank's
    /// part), or the last token.
    fn number(&self, x: &mut u64) {
        *x = match *x {
            x if x == self.served_vocab - 1 => self.vocab - 1,
            x if self.made_of(x, self.served_vocab / 2) => {
                x / (self.served_vocab / 2) * (self.vocab / 2)
            }
            x if self.made_of(x, self.served_ffn / 2) => x / (self.served_ffn / 2) * (self.ffn / 2),
            x if self.made_of(x, self.served_head / 2) => {
                x / (self.served_head / 2) * (self.head / 2)
            }
            x => x,
        };
    }

    fn int(&self, x: &mut i64) {
        let mut size = x.unsigned_abs();
        self.number(&mut size);
        // No larger than it was, so it fits.
        *x = x.signum() * i64::try_from(size).unwrap_or(i64::MAX);
    }

    fn linear(&self, l: &mut LinearWire) {
        self.int(&mut l.constant);
        l.terms.iter_mut().for_each(|(k, _)| self.int(k));
    }

    fn affine(&self, a: &mut AffineWire) {
        self.linear(&mut a.linear);
        for (k, w) in &mut a.words {
            self.int(k);
            self.linear(&mut w.index);
        }
    }

    fn cell(&self, c: &mut CellWire) {
        self.affine(&mut c.offset);
    }

    fn view(&self, v: &mut ViewWire) {
        v.bounds.iter_mut().for_each(|x| self.linear(x));
        v.guards.iter_mut().for_each(|x| self.affine(x));
        v.cells
            .iter_mut()
            .chain(&mut v.write_units)
            .for_each(|x| self.cell(x));
    }

    fn pin(&self, p: &mut PinWire) {
        p.guards.iter_mut().for_each(|x| self.affine(x));
        self.linear(&mut p.count);
    }

    fn target(&self, t: &mut TargetWire) {
        [&mut t.group, &mut t.index, &mut t.element]
            .into_iter()
            .for_each(|x| self.affine(x));
        t.pin.iter_mut().for_each(|x| self.pin(x));
    }

    fn family(&self, f: &mut FamilyWire) {
        f.bounds.iter_mut().for_each(|x| self.linear(x));
        f.guards.iter_mut().for_each(|x| self.affine(x));
        self.affine(&mut f.value);
    }

    fn fact(&self, a: &mut AssertWire) {
        match a {
            AssertWire::Stores { view: v, target: t } => {
                self.view(v);
                self.target(t);
            }
            AssertWire::AllHold {
                bounds,
                guards,
                conclusion: x,
                ..
            }
            | AssertWire::Distinct {
                bounds,
                guards,
                value: x,
                ..
            } => {
                bounds.iter_mut().for_each(|x| self.linear(x));
                guards.iter_mut().for_each(|x| self.affine(x));
                self.affine(x);
            }
            AssertWire::Apart { left, right } => {
                self.family(left);
                self.family(right);
            }
        }
    }

    /// The widths of `c`, in its views, facts, values and arguments. A launch's grid stays: it is
    /// the served kernel's.
    fn contract(&self, c: &mut ContractWire) {
        for e in &mut c.events {
            e.reads
                .iter_mut()
                .chain(&mut e.writes)
                .for_each(|x| self.view(x));
            e.int_pre
                .iter_mut()
                .chain(&mut e.int_post)
                .for_each(|x| self.fact(x));
            for a in e.launches.iter_mut().flat_map(|l| &mut l.args) {
                match a {
                    ArgWire::Ptr { offset: x, .. } | ArgWire::Scalar { value: x, .. } => {
                        self.affine(x)
                    }
                    ArgWire::Null => {}
                }
            }
        }
        self.affine(&mut c.items);
        for p in &mut c.inputs {
            self.view(&mut p.view);
            self.affine(&mut p.members);
            p.zero.iter_mut().for_each(|x| self.affine(x));
            p.pin.iter_mut().for_each(|x| self.pin(x));
        }
        c.body.iter_mut().for_each(|n| self.affine(&mut n.len));
        for o in &mut c.outputs {
            self.view(&mut o.view);
            o.live.iter_mut().for_each(|x| self.affine(x));
            o.pin.iter_mut().for_each(|x| self.pin(x));
        }
    }

    /// The widths of `built`: of its contract, its binding, and the bytes of its buffers.
    fn built(&self, built: &mut BuiltWire) {
        let served = built.contract.clone();
        self.contract(&mut built.contract);
        let b = &mut built.binding;
        self.affine(&mut b.item_group);
        self.affine(&mut b.item_index);
        b.inputs
            .iter_mut()
            .chain(&mut b.outputs)
            .for_each(|t| self.target(t));
        cut_buffers(&served, built, |x| self.number(x));
    }
}

/// `need` as one of two GPUs would have it: the first or the second of two parts or copies.
pub(super) fn as_of_two<'a>(need: &NeedWire<'a>) -> NeedWire<'a> {
    let part = match need.part {
        PartNeedWire::Split { axis, index, .. } => PartNeedWire::Split {
            axis,
            index: index.min(1),
            count: 2,
        },
        PartNeedWire::Copy { rank, .. } => PartNeedWire::Copy {
            rank: rank.min(1),
            count: 2,
        },
        part => part,
    };
    NeedWire {
        part,
        ..need.clone()
    }
}

/// What the served entry for `need` builds, with the small widths: the entry is asked for the
/// served widths, which it covers.
fn build_as(
    by: Cut,
    all: &KernelCatalogWire,
    need: &NeedWire<'_>,
) -> Result<BuiltWire, &'static str> {
    build_changed(by, all, need, Ok)
}

/// [`build_as`], with what the served entry builds as `change` leaves it, before its widths are
/// cut.
pub(super) fn build_changed(
    by: Cut,
    all: &KernelCatalogWire,
    need: &NeedWire<'_>,
    change: impl FnOnce(BuiltWire) -> Result<BuiltWire, &'static str>,
) -> Result<BuiltWire, &'static str> {
    let mut policy = need.policy.clone();
    let words = policy
        .ops
        .iter_mut()
        .flat_map(|r: &mut RegisteredSpecWire| &mut r.attributes);
    words.for_each(|w| *w = by.grown(*w));
    let op = |o: &NeedOpWire| NeedOpWire {
        node: o.node.clone(),
        mode: o.mode,
        steps: o.steps,
        inputs: o.inputs.clone(),
        op: o.op,
        len: by.grown(o.len),
    };
    let asked = NeedWire {
        policy: &policy,
        leaves: need.leaves,
        target: need.target.clone(),
        ops: need.ops.iter().map(op).collect(),
        bucket: need.bucket,
        max_picked_tokens: need.max_picked_tokens,
        item: need.item,
        part: need.part,
        second_state_layout: need.second_state_layout,
        state_layout: need.state_layout,
        params: need.params.clone(),
        rank: need.rank,
        device: need.device,
        ranks: need.ranks.clone(),
    };
    let mut built = match all.select(&asked) {
        Ok(pick) => change(pick.built)?,
        Err(SelectError::NotBuilt(_, why)) => return Err(why),
        Err(_) => return Err("no served entry covers the need at the served widths"),
    };
    by.built(&mut built);
    Ok(built)
}

/// What the served kernel that stores the weights of a product by input is for one of the small
/// Llama's, asked and cut as [`build_changed`] does.
fn store_llama(
    need: &NeedWire<'_>,
    inputs: u64,
    outputs: &[u64],
) -> Result<BuiltWire, &'static str> {
    static SERVED: LazyLock<KernelCatalogWire> = LazyLock::new(served);
    let [kernel] = &SERVED.weight_relayouts[..] else {
        return Err("the served catalog has not one kernel that stores weights");
    };
    let outputs: Vec<u64> = outputs.iter().map(|n| LLAMA.grown(*n)).collect();
    let mut built = (kernel.build)(need, LLAMA.grown(inputs), &outputs)?;
    LLAMA.built(&mut built);
    Ok(built)
}

fn build(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    static SERVED: LazyLock<KernelCatalogWire> = LazyLock::new(served);
    build_as(LLAMA, &SERVED, need)
}

fn build_with_head(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    static SERVED: LazyLock<KernelCatalogWire> = LazyLock::new(MI210_DRAFTER.catalog);
    build_as(LLAMA_WITH_HEAD, &SERVED, need)
}

fn build_gemma(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    static SERVED: LazyLock<KernelCatalogWire> = LazyLock::new(kernels::text);
    build_as(GEMMA, &SERVED, need)
}

fn build_words(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    static SERVED: LazyLock<KernelCatalogWire> = LazyLock::new(kernels::without_picture);
    build_as(GEMMA, &SERVED, need)
}

fn build_places(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    static SERVED: LazyLock<KernelCatalogWire> = LazyLock::new(kernels::with_picture);
    build_as(GEMMA, &SERVED, need)
}

/// The catalog that `coral serve mi210` serves by, for the small model: every entry, in the same
/// order, at the small widths.
pub fn catalog() -> KernelCatalogWire {
    stored(small(LLAMA, served(), build))
}

/// The same of the catalog that has the passes of a trained draft head too.
pub fn head_catalog() -> KernelCatalogWire {
    stored(small(
        LLAMA_WITH_HEAD,
        (MI210_DRAFTER.catalog)(),
        build_with_head,
    ))
}

/// The same of the catalog for Gemma's width.
pub fn gemma_catalog() -> KernelCatalogWire {
    small(GEMMA, kernels::text(), build_gemma)
}

/// The last token of a request, and up to five draft tokens behind it.
pub const SIX: StepsKept = StepsKept {
    width: std::num::NonZeroU64::MIN.saturating_add(5),
    fresh: None,
};

/// The plans of `mi210-gemma3` by [`gemma_catalog`], which it is given.
///
/// # Errors
/// The plan builder refuses.
pub fn gemma_plans(
    _: ConfigReader,
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    gemma_plans_of(model, catalog, at, SIX)
}

/// [`gemma_plans`] for a model whose rule takes `kept` steps of a request in a record.
///
/// # Errors
/// The plan builder refuses.
pub fn gemma_plans_of(
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
    kept: StepsKept,
) -> Result<Plans, String> {
    plans_on_gpus_with_steps_kept(model, &Parallelism::of(&[2], &HALVES), catalog, at, kept)
        .map_err(|e| format!("plan builder: {e:?}"))
}

/// The same of the two for Gemma with pictures: for records without one, and for those with one.
pub fn gemma_words_catalog() -> KernelCatalogWire {
    small(GEMMA, kernels::without_picture(), build_words)
}
pub fn gemma_places_catalog() -> KernelCatalogWire {
    small(GEMMA, kernels::with_picture(), build_places)
}

fn small(
    by: Cut,
    mut all: KernelCatalogWire,
    build: fn(&NeedWire<'_>) -> Result<BuiltWire, &'static str>,
) -> KernelCatalogWire {
    for e in &mut all.entries {
        by.words(&mut e.covers);
        e.build = KernelBuild::Whole(build);
    }
    all
}

/// `all`, a small Llama's, whose kernels that store weights answer at the small widths too.
fn stored(mut all: KernelCatalogWire) -> KernelCatalogWire {
    all.weight_relayouts
        .iter_mut()
        .for_each(|l| l.build = store_llama);
    all
}

/// `manifest`, a hipBLASLt pick's, with the small widths in its matrices: the backend refuses a
/// call whose buffers do not hold them.
pub fn matrices(by: Cut, manifest: &str) -> String {
    let word = |w: &str| {
        w.parse().map_or(w.to_string(), |mut x| {
            by.number(&mut x);
            x.to_string()
        })
    };
    let line = |l: &str| match l.strip_prefix("family lt-matrix ") {
        Some(of) => format!(
            "family lt-matrix {}\n",
            of.split(' ').map(word).collect::<Vec<_>>().join(" ")
        ),
        None => format!("{l}\n"),
    };
    manifest.lines().map(line).collect()
}
