//! **What each program of the TPU takes and gives**, by the digest of its text: the emitter's own
//! words, one row a program.
//!
//! Made by `make_wires.py` of this folder from what the emitter wrote beside the texts (`programs`,
//! by the test `mesh_rank_texts` of `tests/plans`). Not edited by hand.
//! Each program is for 8 chips, and each array begins at the first byte of its buffer. A line
//! `OnEach` is eight arrays, one a chip.
//!
//! **These programs are frozen.** Their texts are those that an earlier emitter, which is not in
//! this tree, wrote for Llama 3.1 8B. The emitter of this tree writes others, and nobody makes
//! these rows anew. The test `tests/plans/tests/mesh_targets.rs` names them, holds each, and lets
//! no other in.
use crate::table::Lies::*;
use crate::table::{Gives, Row, Takes};
use coral_plan_schema::program::ElementWire::*;
use coral_plan_schema::program::ProgramPlaceWire::*;
use coral_plan_schema::program::ProgramResultWire::*;

/// The programs, by name.
#[rustfmt::skip]
pub(crate) const PROGRAMS: &[Row] = &[
    Row { name: "all8_picked_heads_sampled_k4096_n16032_of512_r32_bf16", text_sha256: "40231a268a6a28337ae58d52728c609a6fdb19f334cf67e40a975cab906625b1",
        takes: &[
            Takes { slot: 0, element: I32, shape: &[32], lies: At(Whole), donated: false },
            Takes { slot: 1, element: U16, shape: &[512, 4096], lies: OnEach, donated: false },
            Takes { slot: 9, element: Bf16, shape: &[16032, 4096], lies: OnEach, donated: false },
            Takes { slot: 17, element: U32, shape: &[32, 7], lies: At(Whole), donated: false },
            Takes { slot: 18, element: I64, shape: &[32], lies: At(Whole), donated: false },
        ],
        gives: &[
            Gives { into: Fresh(19), element: U16, shape: &[32, 4096], lies: OnEach },
            Gives { into: Fresh(27), element: I64, shape: &[32], lies: OnEach },
        ] },
    Row { name: "merged_3ee0057cc111", text_sha256: "3ee0057cc111c6912435b0ce09325cae06c41ed991471efc49a39da248e4eb4f",
        takes: &[
            Takes { slot: 0, element: U16, shape: &[32, 512], lies: OnEach, donated: false },
            Takes { slot: 8, element: U16, shape: &[2048, 128, 2, 1, 128], lies: OnEach, donated: false },
            Takes { slot: 16, element: I32, shape: &[32, 64], lies: At(Whole), donated: false },
            Takes { slot: 17, element: I32, shape: &[32], lies: At(Whole), donated: false },
            Takes { slot: 18, element: I32, shape: &[33], lies: At(Whole), donated: false },
            Takes { slot: 19, element: Bf16, shape: &[4096, 512], lies: OnEach, donated: false },
            Takes { slot: 27, element: U16, shape: &[32, 4096], lies: OnEach, donated: false },
            Takes { slot: 35, element: Bf16, shape: &[4096], lies: OnEach, donated: false },
            Takes { slot: 43, element: Bf16, shape: &[1792, 4096], lies: OnEach, donated: false },
            Takes { slot: 51, element: Bf16, shape: &[1792, 4096], lies: OnEach, donated: false },
            Takes { slot: 59, element: Bf16, shape: &[4096, 1792], lies: OnEach, donated: false },
            Takes { slot: 67, element: Bf16, shape: &[4096], lies: OnEach, donated: false },
            Takes { slot: 75, element: Bf16, shape: &[16032, 4096], lies: OnEach, donated: false },
            Takes { slot: 83, element: U32, shape: &[32, 7], lies: At(Whole), donated: false },
            Takes { slot: 84, element: I64, shape: &[32], lies: At(Whole), donated: false },
        ],
        gives: &[
            Gives { into: Fresh(85), element: I64, shape: &[32], lies: OnEach },
        ] },
    Row { name: "merged_742456447e05", text_sha256: "742456447e05952dfd21bc7f1db16113693a377ddbaa58279a101df78b988f3d",
        takes: &[
            Takes { slot: 0, element: I32, shape: &[32], lies: At(Whole), donated: false },
            Takes { slot: 1, element: U16, shape: &[128256, 4096], lies: OnEach, donated: false },
            Takes { slot: 17, element: I64, shape: &[32], lies: At(Whole), donated: false },
            Takes { slot: 18, element: U16, shape: &[131072, 128], lies: OnEach, donated: false },
            Takes { slot: 42, element: Bf16, shape: &[4096], lies: OnEach, donated: false },
            Takes { slot: 50, element: Bf16, shape: &[512, 4096], lies: OnEach, donated: false },
            Takes { slot: 58, element: Bf16, shape: &[128, 4096], lies: OnEach, donated: false },
            Takes { slot: 66, element: Bf16, shape: &[128, 4096], lies: OnEach, donated: false },
            Takes { slot: 82, element: U16, shape: &[2048, 128, 2, 1, 128], lies: OnEach, donated: true },
            Takes { slot: 90, element: I64, shape: &[32], lies: At(Whole), donated: false },
        ],
        gives: &[
            Gives { into: Fresh(9), element: U16, shape: &[32, 4096], lies: OnEach },
            Gives { into: Fresh(26), element: U16, shape: &[32, 128], lies: OnEach },
            Gives { into: Fresh(34), element: U16, shape: &[32, 128], lies: OnEach },
            Gives { into: Fresh(74), element: U16, shape: &[32, 512], lies: OnEach },
            Gives { into: InPlace(50), element: U16, shape: &[2048, 128, 2, 1, 128], lies: OnEach },
        ] },
    Row { name: "merged_9a68f901a69b", text_sha256: "9a68f901a69b5eabd389185b7442ef09659ea79cbbb8a13e91d4c4518cb17b7b",
        takes: &[
            Takes { slot: 0, element: U16, shape: &[512, 512], lies: OnEach, donated: false },
            Takes { slot: 8, element: U16, shape: &[2048, 128, 2, 1, 128], lies: OnEach, donated: false },
            Takes { slot: 16, element: I32, shape: &[32, 64], lies: At(Whole), donated: false },
            Takes { slot: 17, element: I32, shape: &[32], lies: At(Whole), donated: false },
            Takes { slot: 18, element: I32, shape: &[33], lies: At(Whole), donated: false },
            Takes { slot: 19, element: Bf16, shape: &[4096, 512], lies: OnEach, donated: false },
            Takes { slot: 27, element: U16, shape: &[512, 4096], lies: OnEach, donated: false },
            Takes { slot: 35, element: Bf16, shape: &[4096], lies: OnEach, donated: false },
            Takes { slot: 43, element: Bf16, shape: &[1792, 4096], lies: OnEach, donated: false },
            Takes { slot: 51, element: Bf16, shape: &[1792, 4096], lies: OnEach, donated: false },
            Takes { slot: 59, element: Bf16, shape: &[4096, 1792], lies: OnEach, donated: false },
            Takes { slot: 75, element: Bf16, shape: &[4096], lies: OnEach, donated: false },
            Takes { slot: 83, element: Bf16, shape: &[512, 4096], lies: OnEach, donated: false },
            Takes { slot: 91, element: Bf16, shape: &[128, 4096], lies: OnEach, donated: false },
            Takes { slot: 99, element: Bf16, shape: &[128, 4096], lies: OnEach, donated: false },
            Takes { slot: 107, element: U16, shape: &[512, 128], lies: OnEach, donated: false },
            Takes { slot: 115, element: U16, shape: &[512, 128], lies: OnEach, donated: false },
            Takes { slot: 131, element: U16, shape: &[2048, 128, 2, 1, 128], lies: OnEach, donated: true },
            Takes { slot: 139, element: I64, shape: &[512], lies: At(Whole), donated: false },
        ],
        gives: &[
            Gives { into: Fresh(67), element: U16, shape: &[512, 4096], lies: OnEach },
            Gives { into: Fresh(123), element: U16, shape: &[512, 512], lies: OnEach },
            Gives { into: InPlace(115), element: U16, shape: &[2048, 128, 2, 1, 128], lies: OnEach },
        ] },
    Row { name: "merged_ab3adbd8e8ef", text_sha256: "ab3adbd8e8eff9942a67a8127f3b7ee38d92af8eca15b45647530e535bf3eba2",
        takes: &[
            Takes { slot: 0, element: U16, shape: &[32, 512], lies: OnEach, donated: false },
            Takes { slot: 8, element: U16, shape: &[2048, 128, 2, 1, 128], lies: OnEach, donated: false },
            Takes { slot: 16, element: I32, shape: &[32, 64], lies: At(Whole), donated: false },
            Takes { slot: 17, element: I32, shape: &[32], lies: At(Whole), donated: false },
            Takes { slot: 18, element: I32, shape: &[33], lies: At(Whole), donated: false },
            Takes { slot: 19, element: Bf16, shape: &[4096, 512], lies: OnEach, donated: false },
            Takes { slot: 27, element: U16, shape: &[32, 4096], lies: OnEach, donated: false },
            Takes { slot: 35, element: Bf16, shape: &[4096], lies: OnEach, donated: false },
            Takes { slot: 43, element: Bf16, shape: &[1792, 4096], lies: OnEach, donated: false },
            Takes { slot: 51, element: Bf16, shape: &[1792, 4096], lies: OnEach, donated: false },
            Takes { slot: 59, element: Bf16, shape: &[4096, 1792], lies: OnEach, donated: false },
            Takes { slot: 75, element: Bf16, shape: &[4096], lies: OnEach, donated: false },
            Takes { slot: 83, element: Bf16, shape: &[512, 4096], lies: OnEach, donated: false },
            Takes { slot: 91, element: Bf16, shape: &[128, 4096], lies: OnEach, donated: false },
            Takes { slot: 99, element: Bf16, shape: &[128, 4096], lies: OnEach, donated: false },
            Takes { slot: 107, element: U16, shape: &[32, 128], lies: OnEach, donated: false },
            Takes { slot: 115, element: U16, shape: &[32, 128], lies: OnEach, donated: false },
            Takes { slot: 131, element: U16, shape: &[2048, 128, 2, 1, 128], lies: OnEach, donated: true },
            Takes { slot: 139, element: I64, shape: &[32], lies: At(Whole), donated: false },
        ],
        gives: &[
            Gives { into: Fresh(67), element: U16, shape: &[32, 4096], lies: OnEach },
            Gives { into: Fresh(123), element: U16, shape: &[32, 512], lies: OnEach },
            Gives { into: InPlace(115), element: U16, shape: &[2048, 128, 2, 1, 128], lies: OnEach },
        ] },
    Row { name: "merged_aca3b89e04fb", text_sha256: "aca3b89e04fb490d6407186698317baf0d326f3284ee78a33499fe3dfaf31225",
        takes: &[
            Takes { slot: 0, element: I32, shape: &[512], lies: At(Whole), donated: false },
            Takes { slot: 1, element: U16, shape: &[128256, 4096], lies: OnEach, donated: false },
            Takes { slot: 17, element: I64, shape: &[512], lies: At(Whole), donated: false },
            Takes { slot: 18, element: U16, shape: &[131072, 128], lies: OnEach, donated: false },
            Takes { slot: 42, element: Bf16, shape: &[4096], lies: OnEach, donated: false },
            Takes { slot: 50, element: Bf16, shape: &[512, 4096], lies: OnEach, donated: false },
            Takes { slot: 58, element: Bf16, shape: &[128, 4096], lies: OnEach, donated: false },
            Takes { slot: 66, element: Bf16, shape: &[128, 4096], lies: OnEach, donated: false },
            Takes { slot: 82, element: U16, shape: &[2048, 128, 2, 1, 128], lies: OnEach, donated: true },
            Takes { slot: 90, element: I64, shape: &[512], lies: At(Whole), donated: false },
        ],
        gives: &[
            Gives { into: Fresh(9), element: U16, shape: &[512, 4096], lies: OnEach },
            Gives { into: Fresh(26), element: U16, shape: &[512, 128], lies: OnEach },
            Gives { into: Fresh(34), element: U16, shape: &[512, 128], lies: OnEach },
            Gives { into: Fresh(74), element: U16, shape: &[512, 512], lies: OnEach },
            Gives { into: InPlace(50), element: U16, shape: &[2048, 128, 2, 1, 128], lies: OnEach },
        ] },
    Row { name: "merged_e94a42b33629", text_sha256: "e94a42b3362914a7be91523f2695407907aace7f6a68f745c4601c1fbb516d2f",
        takes: &[
            Takes { slot: 0, element: U16, shape: &[512, 512], lies: OnEach, donated: false },
            Takes { slot: 8, element: U16, shape: &[2048, 128, 2, 1, 128], lies: OnEach, donated: false },
            Takes { slot: 16, element: I32, shape: &[32, 64], lies: At(Whole), donated: false },
            Takes { slot: 17, element: I32, shape: &[32], lies: At(Whole), donated: false },
            Takes { slot: 18, element: I32, shape: &[33], lies: At(Whole), donated: false },
            Takes { slot: 19, element: Bf16, shape: &[4096, 512], lies: OnEach, donated: false },
            Takes { slot: 27, element: U16, shape: &[512, 4096], lies: OnEach, donated: false },
            Takes { slot: 35, element: Bf16, shape: &[4096], lies: OnEach, donated: false },
            Takes { slot: 43, element: Bf16, shape: &[1792, 4096], lies: OnEach, donated: false },
            Takes { slot: 51, element: Bf16, shape: &[1792, 4096], lies: OnEach, donated: false },
            Takes { slot: 59, element: Bf16, shape: &[4096, 1792], lies: OnEach, donated: false },
            Takes { slot: 67, element: Bf16, shape: &[4096], lies: OnEach, donated: false },
        ],
        gives: &[
            Gives { into: Fresh(75), element: U16, shape: &[512, 4096], lies: OnEach },
        ] },
];
