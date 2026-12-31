//! **The tiny Gemma 3 with its picture part on the CPU**: the plans that a server of it opens,
//! built as the MI210's are (`coral_gemma3_mi210`'s `MI210_GEMMA3_PICTURES`) from the CPU's
//! catalog. The text is that of [`crate::authors::gemma3`] with a window of [`WINDOW`] places, one
//! that a whole picture fits in, as in the published sizes; the picture part is that of
//! [`crate::authors::siglip`].
//!
//! The sliding-window layers have a store of their own, whose old pages leave a request while it
//! runs.
use crate::authors::gemma3::{numbers, weights, CONFIG};
use crate::authors::siglip::PICTURE_KEYS;
use crate::gemma3::{PAGES, PAGE_ROWS, TABLE};
use crate::tiny::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST, HOST_SLICE_DIGEST};
use crate::tiny::plan::DEVICE;
use coral_cpu_kernels::aux_inputs::{encoder, encoder_in_halves, places, token_only_catalog, ONE};
use coral_cpu_kernels::TARGET;
use coral_model_gemma3::pictures::{Gemma3Pictures, WithPictures, HALVES_WITH_PICTURES};
use coral_model_gemma3::vision::BY_PATCHES;
use coral_planner_lm::plan::halves::{
    plans_on_gpus_with_aux_inputs, split_but, AuxInputKernels, ByRows, Parallelism,
};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::one_card::{target, StepsKept};
use coral_planner_lm::plan::{build_with_extra_plans, Beside, ExtraPlan, Plans, Target, WalkStep};
use coral_plan_schema::graph::{ModelGraph, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::{
    BatchBucketListWire, KernelCatalogWire, PartPatternWire, BatchBucketWire,
};
use coral_plan_schema::model::CheckpointTensorWire;
use coral_plan_schema::token_step::{TokenFamily, TokenModel, STAGE_VALUE};
use std::collections::BTreeMap;

/// The places that a layer with a window sees: more than a picture has, as in the published model,
/// and whole pages, as the contracts of the cards ask.
pub const WINDOW: u64 = 8;
/// The rows of a picture.
pub const PLACES: u32 = 4;
/// The model's vocabulary. Token `VOCAB + k` of a prompt stands for row `k` of a picture.
pub const VOCAB: u32 = 32;
/// The bytes of a picture: three planes of 16 x 16.
pub const PICTURE: [u64; 3] = [3, 16, 16];
/// The classes of a record without a picture's row.
pub const TEXT: &[BatchBucketWire] = &[
    BatchBucketWire {
        requests: 4,
        tokens: 8,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 1,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 8,
    },
];
/// Those of a record with one. Each takes a whole picture.
pub const WITH_PICTURES: &[BatchBucketWire] = &[
    BatchBucketWire {
        requests: 4,
        tokens: 8,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 8,
    },
];
/// The same with a small class in front, for a record with one picture and two tokens more: as the
/// served model has a step of 320 rows for a picture of 256.
pub const WITH_A_SMALL_ONE: &[BatchBucketWire] = &[
    BatchBucketWire {
        requests: 4,
        tokens: 6,
    },
    BatchBucketWire {
        requests: 4,
        tokens: 8,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 8,
    },
];

/// The model's `config.json`: the text's settings under `text_config`, as a checkpoint with images
/// has them.
///
/// # Errors
/// The text's settings are no JSON object.
pub fn config_json() -> Result<String, String> {
    let read =
        |text: &str| serde_json::from_str::<serde_json::Value>(text).map_err(|e| e.to_string());
    let mut text = read(CONFIG)?;
    let mut whole = read(&format!("{{{PICTURE_KEYS}}}"))?;
    let (Some(inner), Some(outer)) = (text.as_object_mut(), whole.as_object_mut()) else {
        return Err("no object".into());
    };
    for name in [
        "architectures",
        "bos_token_id",
        "pad_token_id",
        "transformers_version",
    ] {
        inner.remove(name);
    }
    outer.insert(
        "eos_token_id".into(),
        inner.remove("eos_token_id").ok_or("no last word")?,
    );
    outer.insert("torch_dtype".into(), inner["torch_dtype"].clone());
    outer.insert(
        "architectures".into(),
        vec!["Gemma3ForConditionalGeneration"].into(),
    );
    outer.insert("model_type".into(), "gemma3".into());
    inner.insert("sliding_window".into(), WINDOW.into());
    outer.insert("text_config".into(), text);
    Ok(whole.to_string())
}

/// The model as a server takes it.
///
/// # Errors
/// A setting that the graph does not compute.
pub fn model() -> Result<TokenModel, String> {
    Gemma3Pictures
        .read(crate::config(&config_json()?)?)
        .map_err(|e| format!("{e:?}"))
}

/// The same with its picture part's nodes.
///
/// # Errors
/// As [`model`].
pub fn with_nodes() -> Result<WithPictures, String> {
    WithPictures::read(&mut crate::config(&config_json()?)?).map_err(|e| format!("{e:?}"))
}

/// The numbers of each tensor of `m`'s checkpoint, by its name: the text's own, and those that the
/// published answers' picture part has.
///
/// # Errors
/// The text's own weights do not build.
pub fn stored(m: &TokenModel) -> Result<BTreeMap<String, Vec<f32>>, String> {
    let text: BTreeMap<String, Vec<f32>> =
        weights()?.into_iter().map(|w| (w.name, w.values)).collect();
    let of = |t: &CheckpointTensorWire| {
        let own = text.get(t.name.strip_prefix("language_model.").unwrap_or(&t.name));
        (
            t.name.clone(),
            own.cloned()
                .unwrap_or_else(|| numbers(&t.name, t.shape.iter().product())),
        )
    };
    Ok(m.reference
        .data
        .weights
        .iter()
        .flat_map(|w| &w.tensors)
        .map(of)
        .collect())
}

/// What a control changes of the text's kernels, of those for pictures' rows and of the encoder's.
pub type Change<'a> = &'a dyn Fn(&mut [KernelCatalogWire; 3]);

/// **The plans of `m`** with `pages` pages in the store that keeps every page and in the one with a
/// sliding window, and room for the rows of `units` pictures, by the kernels as `change` leaves
/// them. `reads`: the classes of a record with a picture's row.
///
/// # Errors
/// What the plan builder refuses, or a catalog that does not build.
pub fn plans_of(
    m: &TokenModel,
    pages: [u64; 2],
    units: u64,
    reads: &'static [BatchBucketWire],
    change: Change<'_>,
) -> Result<Plans, String> {
    let all = kernels(1, units, reads, change)?;
    let [own, of_pictures, makes] = &all;
    let b = AuxInputKernels {
        makes: (makes, ONE),
        rows: None,
        reads: (of_pictures, reads),
    };
    let on = Parallelism::of(&[1], &HALVES_WITH_PICTURES);
    plans_on_gpus_with_aux_inputs(
        m,
        &on,
        own,
        &placed(&[DEVICE], pages),
        StepsKept::ONE_STEP,
        &b,
    )
    .map_err(|e| format!("plan builder: {e:?}"))
}

/// Where the plans run and what they have room for.
fn placed(devices: &[u64], pages: [u64; 2]) -> Placement {
    Placement {
        device_kind: TARGET.to_string(),
        backend: TARGET.to_string(),
        devices: devices.to_vec(),
        rows_per_page: PAGE_ROWS,
        pages: pages.to_vec(),
        slots: TABLE.0 as u64,
        recurrent_states: None,
        copy_digest: COPY_DIGEST.to_vec(),
        host_copy_digest: HOST_COPY_DIGEST.to_vec(),
        host_read_digest: HOST_READ_DIGEST.to_vec(),
        host_slice_digest: HOST_SLICE_DIGEST.to_vec(),
    }
}

/// `kernels` for records of these classes on so many devices. The CPU's kernels take any number of
/// rows; their entries list the classes that other tests use.
fn for_classes(
    devices: u64,
    mut kernels: KernelCatalogWire,
    classes: &[BatchBucketWire],
) -> KernelCatalogWire {
    kernels.batch_buckets = vec![BatchBucketListWire {
        devices,
        buckets: classes.to_vec(),
    }];
    kernels
        .entries
        .iter_mut()
        .for_each(|e| e.covers.buckets = classes.to_vec());
    kernels
}

/// The kernels of the text, of the records with a picture's row and of the encoder on so many
/// devices, as `change` leaves them.
fn kernels(
    devices: u64,
    units: u64,
    reads: &'static [BatchBucketWire],
    change: Change<'_>,
) -> Result<[KernelCatalogWire; 3], String> {
    let mut all = [
        for_classes(devices, token_only_catalog(TEXT)?, TEXT),
        for_classes(devices, places(reads, units)?, reads),
        for_classes(devices, encoder()?, ONE),
    ];
    if devices > 1 {
        // Each device computes a copy of every operator.
        let entries = all.iter_mut().flat_map(|c| &mut c.entries);
        entries.for_each(|e| e.covers.parts = vec![PartPatternWire::Copy { count: devices }]);
    }
    change(&mut all);
    Ok(all)
}

/// **The plans of the model with pictures on several devices of which each computes the whole
/// text**: no value of the text goes from one to another. The plan builder's own
/// [`plans_on_gpus_with_aux_inputs`] cuts the text on more than one card, and the CPU has no
/// kernels for a cut text. `halves`: each of two devices computes half of a picture's patches, as
/// [`coral_model_gemma3::vision::BY_PATCHES`] says; else each the whole picture.
///
/// # Errors
/// What the plan builder refuses, or a catalog that does not build.
pub fn plans_on_each(m: &WithPictures, devices: &[u64], halves: bool) -> Result<Plans, String> {
    let (m, vision, n) = (&m.text, &m.vision, devices.len() as u64);
    let mut all = kernels(n, 16, WITH_PICTURES, &|_| ())?;
    if halves {
        all[2] = for_classes(n, encoder_in_halves()?, ONE);
    }
    let [own, of_pictures, encodes] = &all;
    let refused = |e| format!("plan builder: {e:?}");
    let on = |own: &KernelCatalogWire, devices: &[u64]| {
        target(
            m,
            own,
            &placed(devices, [PAGES; 2]),
            StepsKept::ONE_STEP,
            None,
            &[],
        )
        .map_err(refused)
    };
    // A page of each device has the whole of its rows, as one device's has.
    let alone = on(&for_classes(1, own.clone(), TEXT), &devices[..1])?;
    let t = Target {
        pool: alone.pool,
        ..on(own, devices)?
    };
    let layer_of = |n: NodeIxWire| m.region_of.get(n.0 as usize).copied().flatten();
    // The split is asked of a graph in which no step reads an earlier one: it wants each kept value
    // cut, and here each device keeps the whole of them.
    let mut asked = m.graph.clone();
    asked
        .nodes
        .iter_mut()
        .flat_map(|n| &mut n.inputs)
        .for_each(|(_, reach)| *reach = Reach::Now);
    let (first, cut) = (vision.before_the_patches(), vision.by_patches());
    let rows = ByRows {
        lines: &BY_PATCHES,
        first: &first,
        cut: &cut,
    };
    let split = split_but(
        &mut asked,
        &[],
        &m.graph.computed().into_iter().collect(),
        halves.then_some(&rows),
        n,
    )?;
    let graph = ModelGraph {
        ops: asked.ops,
        ..m.graph.clone()
    };
    let mut layout = split.layout(m, &graph, &layer_of)?;
    // Which nodes the steps that make a picture's rows have, and which the text's.
    let stages = &m.reference.data.graph.stages;
    let of = |s: &WalkStep, makes: bool| {
        let node = s.item.node().0;
        (0..)
            .zip(stages)
            .any(|(at, stage)| (at >= STAGE_VALUE) == makes && stage.nodes.contains(&node))
    };
    let steps = std::mem::take(&mut layout.steps);
    let making: Vec<WalkStep> = steps.iter().filter(|s| of(s, true)).cloned().collect();
    layout.steps = steps.into_iter().filter(|s| of(s, false)).collect();
    let text = layout.steps.clone();
    let makes = ONE.iter().map(|rows| ExtraPlan {
        steps: &making,
        kernels: encodes,
        rows: *rows,
        does: Beside::Makes,
    });
    let using = WITH_PICTURES.iter().map(|rows| ExtraPlan {
        steps: &text,
        kernels: of_pictures,
        rows: *rows,
        does: Beside::Uses,
    });
    build_with_extra_plans(layout, own, &t, &makes.chain(using).collect::<Vec<_>>())
        .map_err(refused)
}

/// The plans of [`model`] with as many pages as the text's tests have, and 16 pictures' rows.
///
/// # Errors
/// As [`plans_of`].
pub fn plans() -> Result<Plans, String> {
    plans_of(&model()?, [PAGES; 2], 16, WITH_PICTURES, &|_| ())
}
