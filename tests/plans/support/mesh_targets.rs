//! **Who writes the texts of each target on a TPU** ([`TARGETS`]). A target's texts are those of
//! one commit of the emitter (`std/lowerings/stablehlo`): of this tree's, and then the tests of its
//! texts ask that the emitter of today still writes them, byte for byte; or of an earlier one, and
//! then they are frozen, files with digests that nobody writes anew. Only a target on v5e may be
//! frozen: those chips are gone, and no text for them can be judged again.

use coral_kernel_tpu::programs::{V5E, V6E};
use coral_lowering_stablehlo::emit::NormInput;

/// A program of a frozen target: its name, the SHA-256 of its text, and that of the question by
/// which a start asks for it. The last is empty where the program runs alone and is asked for by
/// its name.
pub type FrozenProgram = [&'static str; 3];

/// Whose texts a target has.
#[derive(Clone, Copy)]
pub enum WhoseTexts {
    /// Those that the emitter of this tree writes.
    OfThisTree,
    /// Those of an earlier emitter, named by their digests. `first_lines` has of each text a line
    /// `text <SHA-256> <program>` and behind it what the text begins with.
    Frozen {
        programs: &'static [FrozenProgram],
        first_lines: &'static str,
    },
}

/// A target: its name on the command line, and the word by which its plans name their chips.
#[derive(Clone, Copy)]
pub struct TextsTarget {
    pub name: &'static str,
    pub chips: &'static str,
    /// What its norms compute on behind a rounded sum: a word that changes the text, so whoever
    /// writes the target's texts asks for it here.
    pub norms: NormInput,
    pub texts: WhoseTexts,
}

/// The one kind of chips whose targets may be frozen.
const GONE: &str = V5E;

/// Every target on a TPU.
pub const TARGETS: &[TextsTarget] = &[
    TextsTarget {
        name: "tpu",
        chips: GONE,
        norms: NormInput::AsStored,
        texts: WhoseTexts::Frozen {
            programs: TPU,
            first_lines: include_str!("../tests/mesh_targets/tpu.txt"),
        },
    },
    TextsTarget {
        name: "tpu-v6e",
        chips: V6E,
        norms: NormInput::AsStored,
        texts: WhoseTexts::OfThisTree,
    },
    TextsTarget {
        name: "tpu-gemma3",
        chips: V6E,
        norms: NormInput::AsStored,
        texts: WhoseTexts::OfThisTree,
    },
    TextsTarget {
        name: "tpu-deepseek2",
        chips: V6E,
        norms: NormInput::AsStored,
        texts: WhoseTexts::OfThisTree,
    },
    TextsTarget {
        name: "tpu-gemma3-pictures",
        chips: V6E,
        norms: NormInput::AsStored,
        texts: WhoseTexts::OfThisTree,
    },
    TextsTarget {
        name: "tpu-deepseek4",
        chips: V6E,
        norms: NormInput::AsStored,
        texts: WhoseTexts::OfThisTree,
    },
];

/// Llama 3.1 8B.
const TPU: &[FrozenProgram] = &[
    [
        "all8_picked_heads_sampled_k4096_n16032_of512_r32_bf16",
        "40231a268a6a28337ae58d52728c609a6fdb19f334cf67e40a975cab906625b1",
        "",
    ],
    [
        "merged_3ee0057cc111",
        "3ee0057cc111c6912435b0ce09325cae06c41ed991471efc49a39da248e4eb4f",
        "bbda5be631cd88a326a20c2ec9b4d6a0e5c02bc771db47a4f43499dbc6d56b1d",
    ],
    [
        "merged_742456447e05",
        "742456447e05952dfd21bc7f1db16113693a377ddbaa58279a101df78b988f3d",
        "e2ac4c002659379f7a80bdf620482e88a0a630bedfc274dcf3e3b6f66f3f62b5",
    ],
    [
        "merged_9a68f901a69b",
        "9a68f901a69b5eabd389185b7442ef09659ea79cbbb8a13e91d4c4518cb17b7b",
        "3dead504f74347be9c803b797fce07ae7ff37b3806ab12ab0a2af05e428cfd4d",
    ],
    [
        "merged_ab3adbd8e8ef",
        "ab3adbd8e8eff9942a67a8127f3b7ee38d92af8eca15b45647530e535bf3eba2",
        "dc41a1ec126f93b90be3ae1db44491b7c3d72da07ed54f358a0fcd96b74a6c9c",
    ],
    [
        "merged_aca3b89e04fb",
        "aca3b89e04fb490d6407186698317baf0d326f3284ee78a33499fe3dfaf31225",
        "94458835d4cf48e66bd1a796509dfdb0f6c2f6fbcdc57e5d766c1ac3f5850a87",
    ],
    [
        "merged_e94a42b33629",
        "e94a42b3362914a7be91523f2695407907aace7f6a68f745c4601c1fbb516d2f",
        "3afaa9abd7c2407bb175cdda898a68d5606deff3681e890a14b208f09c24bd14",
    ],
];

impl TextsTarget {
    /// Whether the texts that the emitter of this tree writes are held to the tables of a start.
    ///
    /// # Errors
    /// The target is frozen and may not be.
    pub fn asks_this_tree(&self) -> Result<bool, String> {
        match self.texts {
            WhoseTexts::OfThisTree => Ok(true),
            WhoseTexts::Frozen { .. } if self.chips == GONE => Ok(false),
            WhoseTexts::Frozen { .. } => Err(format!(
                "{}: its texts are said to be frozen, and it is for {}: only a target for {GONE} may be",
                self.name, self.chips
            )),
        }
    }
}

/// The target of this name.
///
/// # Errors
/// The table has none.
pub fn target(name: &str) -> Result<&'static TextsTarget, String> {
    let found = TARGETS.iter().find(|t| t.name == name);
    found.ok_or_else(|| format!("{name}: no such target in tests/plans/support/mesh_targets.rs"))
}
