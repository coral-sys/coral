//! What the drafter of Qwen3.6 starts from: the small extra layer of the checkpoint (`mtp.*`) that
//! proposes the tokens after the next one.
use crate::binaries::code::*;
use crate::picks::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::bits::bits_of;
use coral_kernel_contract_parts::draft::draft_row;

/// This project's kernel, which joins the word's row and the hidden one, and cuBLASLt's product
/// `mtp.fc` behind it, as one contract: what the drafter's layer reads. The product takes every
/// captured token, and `joined` has one for each of them.
///
/// The kernel has one block a token, each token a lane of its own: one token and one hidden row a
/// lane (`T`, `Tsrc`), and one place in its ring of tokens. With one place no bit of a lane's
/// position counts, so `pos_p`, which the kernel reads all the same, gets the tokens.
///
/// It tests no token: at a token past the table it reads past the table, and it takes one below 0
/// as token 0, which nothing tells. It has a block for every captured token, so a token past the
/// live ones needs a token of the vocabulary too, any one.
///
/// Each half is rounded to bf16 where it is stored. The four words of the launch's tag are read by
/// nothing.
///
/// It is for the FP8 checkpoint, which keeps `mtp.fc` in 16 bits. There the attention's output is a
/// product of the same sizes on FP8 rows and weights, and a plan builder, which chooses by the
/// operator and its sizes, would have two kernels for either.
#[kernel_contract(
    { start: MTP_IN_BF16, into: each LT_Q36_OUT, VOCAB: 248_320, WIDTH: 2048, EPS_NUM: 1, EPS_DEN: 1_000_000, EPS_BITS: bits_of(EPS_NUM, EPS_DEN), on: UNSERVED },
)]
pub fn mtp_in_fc<
    const VOCAB: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const EPS_BITS: u32,
    tokens: Live<ROWS>,
    into: Each<ROWS>,
    WORKSPACE_MAX: Of<into>,
>(
    io: draft_row::Buffers<bf16, VOCAB, WIDTH, EPS_NUM, EPS_DEN, tokens>,
    joined: Scratch![bf16; ROWS, WIDTH + WIDTH],
    workspace: Scratch![f32; WORKSPACE_MAX / size(f32)],
) {
    built(into {
        K: WIDTH + WIDTH,
        N: WIDTH,
    });
    let started = launch(
        [ROWS],
        start {
            tag_id: 0,
            tag_decl: 0,
            tag_launch: 0,
            tag_parts: 0,
            ids: &io.tok,
            pos_p: io.tok,
            table: &io.table,
            hsrc: &io.h,
            sel: NULL,
            we: &flat(io.w_word, ROWS),
            wh: &flat(io.w_h, ROWS),
            cat: &mut joined,
            hidden: WIDTH,
            ring: 1,
            T: 1,
            Tsrc: 1,
            eps: bits(EPS_BITS),
        },
    );
    let multiplied = call(into {
        weight: &flat(io.w, ROWS),
        x: &joined,
        d: &mut io.d,
        rows: ROWS,
        workspace: space(workspace),
        workspace_bytes: WORKSPACE_MAX,
    })
    .after(started);
    // a library's work area. No source that we have shows that what stood there before changes no
    // result, and we found no sentence of the vendor that says so; it is believed.
    changes_nothing![at multiplied: all_of(workspace)];
    draft_row(started, io);
    requires![at started: forall |t < ROWS| 0 <= io.tok[t] && io.tok[t] < VOCAB];
    in_ranges![];
}
