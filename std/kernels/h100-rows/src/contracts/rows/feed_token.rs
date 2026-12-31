//! The token each batch token computes on, from the host or from an earlier step.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::table::feed_token;

/// The MI210's text, which PyTorch's compiler makes of PyTorch's own operations, built for sm_90:
/// one launch for all tokens of a class. It tests the word that it stores and not `src`: a token
/// that the device feeds and whose `src` is no entry reads outside the kept picks, so the facts on
/// `src` are what keeps it inside. For a token that the host feeds it loads entry 0 and does not
/// use `src`. It writes a token of the vocabulary for the tokens past the live ones too: with
/// `EVERY_ROW` the text says so, for a kernel that tests no token and reads the table at every
/// captured token.
#[kernel_contract(
    { binary: IND_2E3EC014_SM90, VOCAB: 128_256, EVERY_ROW: false, on: [ONE_GPU, TWO_GPU_COPY] },
    { binary: IND_2E3EC014_SM90, VOCAB: 102_400, EVERY_ROW: false, on: UNSERVED },
    { binary: IND_2E3EC014_SM90, VOCAB: 248_320, EVERY_ROW: false, on: UNSERVED },
    { binary: IND_2E3EC014_SM90, VOCAB: 248_320, EVERY_ROW: true, on: UNSERVED },
    { binary: IND_2E3EC014_SM90, VOCAB: 129_280, EVERY_ROW: true, on: UNSERVED },
)]
pub fn feed<
    const VOCAB: usize,
    const EVERY_ROW: bool,
    tokens: Live<ROWS>,
    prev: Live<KEPT>,
    XBLOCK: Of<binary>,
>(
    io: feed_token::Buffers<VOCAB, tokens, prev>,
) {
    let l = launch(
        [div_ceil(ROWS, XBLOCK)],
        binary {
            in_ptr0: &io.has,
            in_ptr1: &io.src,
            in_ptr2: io.last_picks,
            in_ptr3: &io.leaf,
            out_ptr0: &mut io.tok,
            ks0: KEPT,
            ks1: VOCAB,
            xnumel: ROWS,
        },
    );
    if EVERY_ROW {
        ensures![at l: forall |t < ROWS| 0 <= io.tok[t] && io.tok[t] < VOCAB];
    }
    feed_token(l, io);
    in_ranges![];
}
