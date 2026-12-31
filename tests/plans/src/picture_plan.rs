//! **Gemma 3 with its picture encoder on two MI210s**: the served plans of the text and after them
//! one plan that takes one picture and makes its 256 rows on both cards, each card half of its
//! patches, by the contracts of the card's kernels (`catalog_picture`).
//!
//! Nothing here is a stand-in: the decode rule is the served one, whose encoded parameters name the
//! kind of auxiliary input of a request, and the library is `LmLibrary`.
//!
//! The model's graph gets a third kind of step, at the stage `STAGE_VALUE`: it takes in no token,
//! holds one picture, reads the weights, and gives nothing to a client.
use crate::config;
use crate::gemma3_27b::{placement, DRAFTS, SIX};
use crate::read::ReadPlans;
use coral_gemma3_mi210::kernels;
use coral_kernel_mi210::catalog::catalog_picture;
use coral_model_gemma3::config::Gemma3Config;
use coral_model_gemma3::graph::{Gemma3Model, Gemma3Window};
use coral_model_gemma3::pictures::{WithPictures, HALVES_WITH_PICTURES};
use coral_model_gemma3::vision::{Vision, VisionConfig, BY_PATCHES};
use coral_planner_lm::plan::halves::{
    plans_on_gpus_with_aux_inputs, AuxInputKernels, ByRows, Parallelism,
};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::one_card::StepsKept;
use coral_planner_lm::plan::Plans;
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::kernel::*;
use coral_plan_schema::token_step::{with_more_steps, TokenFamily, TokenModel};

/// The classes of a record with a picture, as the tests expect them of the target. A picture has
/// 256 places.
pub const WITH_PICTURES: [BatchBucketWire; 7] = [
    BatchBucketWire {
        requests: 32,
        tokens: 320,
    },
    BatchBucketWire {
        requests: 32,
        tokens: 384,
    },
    BatchBucketWire {
        requests: 32,
        tokens: 512,
    },
    BatchBucketWire {
        requests: 32,
        tokens: 576,
    },
    BatchBucketWire {
        requests: 32,
        tokens: 704,
    },
    BatchBucketWire {
        requests: 32,
        tokens: 1024,
    },
    BatchBucketWire {
        requests: 32,
        tokens: 2048,
    },
];

/// One picture a record.
pub const ONE: BatchBucketWire = BatchBucketWire {
    requests: 1,
    tokens: 1,
};

// ---------------------------------------------------------------- The model and its plans

/// The model with its encoder.
pub struct PictureModel {
    /// The text model as a server takes it. Its graph has the encoder's nodes after its own.
    pub text: TokenModel,
    /// The encoder's nodes.
    pub vision: Vision,
    /// Whether the text reads its rows.
    pub reads: TextBeside,
}

impl PictureModel {
    /// The model as the plan verifier takes it.
    #[must_use]
    pub fn data(&self) -> ModelData {
        model_of(self.text.reference.data.clone())
    }
}

/// The published configuration with `text` and `vision` layers.
///
/// # Errors
/// The published file does not say its layers as this reads them.
pub fn with_layers(text: u64, vision: u64) -> Result<String, String> {
    let mut out = crate::gemma3_27b::TWENTY_SEVEN_B.to_string();
    let mut change = |old: &str, new: String| {
        if out.matches(old).count() != 1 {
            return Err(format!("no single {old}"));
        }
        out = out.replace(old, &new);
        Ok(())
    };
    change(
        "\"num_hidden_layers\": 62,",
        format!("\"num_hidden_layers\": {text},"),
    )?;
    change(
        "\"num_hidden_layers\": 27,",
        format!("\"num_hidden_layers\": {vision},"),
    )?;
    if text < 6 {
        change(
            "\"sliding_window_pattern\": 6,",
            "\"sliding_window_pattern\": 2,".into(),
        )?;
    }
    Ok(out)
}

/// Whether the text reads the picture's rows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TextBeside {
    /// It does not: the graph of the text alone, and the encoder beside it.
    Apart,
    /// Its first operator reads them, and its attention lets each place of a picture see the whole
    /// picture.
    ReadsPictures,
}

/// Whether the encoded parameters of the decode rule name the images as a kind of auxiliary input
/// of a request.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LeafNamed {
    /// The parameters of a rule for text: it gives the leaf no value.
    Unnamed,
    /// The parameters of one kind more.
    Named,
}

/// The model of the configuration in `text`.
///
/// # Errors
/// A setting that the text's graph or the encoder's does not compute.
pub fn model(text: &str, reads: TextBeside, leaf: LeafNamed) -> Result<PictureModel, String> {
    let WithPictures {
        text: mut whole,
        vision,
    } = if reads == TextBeside::ReadsPictures {
        WithPictures::read(&mut config(text)?).map_err(|e| format!("{e:?}"))?
    } else {
        let mut served = Gemma3Window
            .read(config(text)?)
            .map_err(|e| format!("{e:?}"))?;
        let settings = Gemma3Config::read(&mut config(text)?).map_err(|e| format!("{e:?}"))?;
        let m = Gemma3Model::new(settings)?;
        served.reference = m.reference()?;
        let c = VisionConfig::read(&mut config(text)?).map_err(|e| format!("{e:?}"))?;
        WithPictures::beside(&m, served, c, false)?
    };
    if (reads, leaf) == (TextBeside::ReadsPictures, LeafNamed::Named) {
        // As the target reads it: a request may have draft tokens in a step.
        whole.reference = with_more_steps(whole.reference, DRAFTS)?;
    }
    if leaf == LeafNamed::Unnamed {
        // The words of a text's rule alone.
        whole
            .reference
            .data
            .decode
            .iter_mut()
            .for_each(|rule| rule.attributes.truncate(17));
    }
    Ok(PictureModel {
        text: whole,
        vision,
        reads,
    })
}

/// **The plans of `m` on two MI210s**, `pages` pages a card in each of the text's two stores: those
/// that the text's served catalog gives, and after them the encoder's.
///
/// # Errors
/// What the plan builder refuses.
pub fn plans(m: &PictureModel, pages: [u64; 2]) -> Result<ReadPlans, String> {
    plans_at(m, &placement(pages), &kernels::text()).map(ReadPlans::from)
}

/// [`plans`] at the placement `at`, the text's by the kernels of `text`; those of a text that reads
/// the pictures' rows by the card's own.
///
/// # Errors
/// What the plan builder refuses.
pub fn plans_at(
    m: &PictureModel,
    at: &Placement,
    text: &KernelCatalogWire,
) -> Result<Plans, String> {
    let (makes, reads) = (catalog_picture(), kernels::with_picture());
    // The target's records without a picture may have draft tokens.
    let (own, classes, kept) = if m.reads == TextBeside::ReadsPictures {
        (
            kernels::without_picture(),
            reads.classes_on(2).unwrap_or_default(),
            SIX,
        )
    } else {
        (text.clone(), &[][..], StepsKept::ONE_STEP)
    };
    let (first, cut) = (m.vision.before_the_patches(), m.vision.by_patches());
    let rows = Some(ByRows {
        lines: &BY_PATCHES,
        first: &first,
        cut: &cut,
    });
    let b = AuxInputKernels {
        makes: (&makes, &[ONE]),
        rows,
        reads: (&reads, classes),
    };
    plans_on_gpus_with_aux_inputs(
        &m.text,
        &Parallelism::of(&[2], &HALVES_WITH_PICTURES),
        &own,
        at,
        kept,
        &b,
    )
    .map_err(|e| format!("plan builder: {e:?}"))
}
