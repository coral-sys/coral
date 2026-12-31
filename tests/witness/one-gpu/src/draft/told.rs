//! The numbers of this run (`told_two`), and how many records it has.
pub use super::told_two::*;
use super::chunks::{reads_chunk, reads_end};
use coral_runtime_execution::session::control::Stream;
#[cfg(verus_keep_ghost)]
use {
    super::chunks::{numbers, read_chunks},
    super::run::{n_steps, run_chunks},
    coral_runtime_plugin::plugin::serving::stream::TokenReader,
};
use vstd::prelude::*;

verus! {

/// How many records the session runs, the load's among them.
pub const RECORDS: u64 = 4;

/// The addresses between which the records' names lie: room for one a record, each at a multiple
/// of 256.
pub const NAMED: (u64, u64) = (9472, 9472 + 256 * (RECORDS + 1));

/// The draft token of record 2.
pub const DRAFT_TOKEN: u32 = 0;

/// The word that step `s` gives.
pub fn compute_step_token(s: u64) -> (t: u8)
    requires
        1 <= s < n_steps(),
    ensures
        t == token_num(s as nat),
{
    if s == 1 || s == 5 || s == 6 {
        0
    } else {
        1
    }
}

/// The words that the chain of step `s` took in, four bytes each: what a look at the step compares.
pub(crate) fn words_of(s: u64) -> (r: Vec<u8>) {
    match s {
        1 => vec![1, 0, 0, 0],
        2 => vec![0, 0, 0, 0],
        3 => vec![1, 0, 0, 0, 0, 0, 0, 0],
        4 => vec![1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        5 => vec![1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        _ => vec![0, 0, 0, 0, 1, 0, 0, 0],
    }
}

/// Whether the client `q` read its chunks and the end (`run_chunks`).
pub(crate) fn hears<W>(x: &mut Stream<W>, q: u64) -> (b: bool)
    requires
        q < 2 && TokenReader::read(old(x)).len() == 0,
    ensures
        final(x).gate() == old(x).gate() && final(x).asks() == old(x).asks(),
        b ==> read_chunks(TokenReader::read(final(x)), run_chunks(q as nat)),
{
    let (zero, one): ([u8; 1], [u8; 1]) = ([0], [1]);
    proof {
        assert(numbers(zero@) =~= seq![0int]);
        assert(numbers(one@) =~= seq![1int]);
    }
    if q == 0 {
        let ghost c0 = Seq::<Seq<int>>::empty();
        if !reads_chunk(x, &zero, Ghost(c0)) {
            return false;
        }
        let ghost c1 = c0.push(numbers(zero@));
        if !reads_chunk(x, &one, Ghost(c1)) {
            return false;
        }
        let ghost c2 = c1.push(numbers(one@));
        if !reads_chunk(x, &zero, Ghost(c2)) {
            return false;
        }
        let ghost c3 = c2.push(numbers(zero@));
        proof {
            assert(c3 =~= run_chunks(q as nat));
        }
        reads_end(x, Ghost(c3))
    } else {
        let ghost c0 = Seq::<Seq<int>>::empty();
        if !reads_chunk(x, &one, Ghost(c0)) {
            return false;
        }
        let ghost c1 = c0.push(numbers(one@));
        if !reads_chunk(x, &zero, Ghost(c1)) {
            return false;
        }
        let ghost c2 = c1.push(numbers(zero@));
        proof {
            assert(c2 =~= run_chunks(q as nat));
        }
        reads_end(x, Ghost(c2))
    }
}

} // verus!
