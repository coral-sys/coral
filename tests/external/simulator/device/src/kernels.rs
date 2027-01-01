//! The two kernels, on 32-bit words that wrap around, and what each asks of a launch.
use Kind::{Count, Number, Pointer};
use external_simulator_client::memory::Memory;

/// What one argument of a kernel is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// The address of the first word of an array.
    Pointer,
    /// How many words every array has.
    Count,
    /// A number.
    Number,
}

/// One kernel: the digest that a launch names it by, its arguments, and its work.
pub struct Kernel {
    /// The digest.
    pub digest: [u8; 32],
    /// Its arguments, in order. One is the count.
    pub kinds: &'static [Kind],
    /// Its work on the memory, with checked arguments.
    pub run: fn(&mut Memory, &[u64]),
}

/// `text`, then zeros: a kernel of a simulator has no binary to hash, so its digest is its name.
const fn named(text: &[u8]) -> [u8; 32] {
    let mut d = [0; 32];
    let mut i = 0;
    while i < text.len() {
        d[i] = text[i];
        i += 1;
    }
    d
}

/// `to[i] = from[i] * times + plus`. Arguments: from, to, count, times, plus.
pub const AFFINE: [u8; 32] = named(b"simulator/affine");

/// `to[i] = a[i] + b[i]`. Arguments: a, b, to, count.
pub const SUM: [u8; 32] = named(b"simulator/sum");

/// The copy between the host's memory and the device's: the code of each upload and readback.
pub const COPY: [u8; 32] = named(b"simulator/copy");

/// Every kernel of the device.
pub const KERNELS: [Kernel; 2] = [
    Kernel {
        digest: AFFINE,
        kinds: &[Pointer, Pointer, Count, Number, Number],
        run: affine,
    },
    Kernel {
        digest: SUM,
        kinds: &[Pointer, Pointer, Pointer, Count],
        run: sum,
    },
];

/// The bytes of a list of words, as the device keeps them.
pub fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The words that `bytes` hold.
pub fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

/// The words at `at`. The device asked, when it packed the launch, that they are inside one block.
fn load(memory: &Memory, at: u64, count: u64) -> Vec<u32> {
    let bytes = memory.read(at, 4 * count as usize);
    words_of(&bytes.unwrap_or_else(|| unreachable!("the pack asked for these addresses")))
}

/// Stores `words` at `at`, which the device asked for as in [`load`].
fn store(memory: &mut Memory, at: u64, words: impl Iterator<Item = u32>) {
    let all = memory.write(at, &bytes_of(&words.collect::<Vec<u32>>()));
    assert!(all, "the pack asked for these addresses");
}

fn affine(memory: &mut Memory, args: &[u64]) {
    let from = load(memory, args[0], args[2]);
    let (times, plus) = (args[3] as u32, args[4] as u32);
    store(
        memory,
        args[1],
        from.into_iter()
            .map(|w| w.wrapping_mul(times).wrapping_add(plus)),
    );
}

fn sum(memory: &mut Memory, args: &[u64]) {
    let (a, b) = (
        load(memory, args[0], args[3]),
        load(memory, args[1], args[3]),
    );
    store(
        memory,
        args[2],
        a.into_iter().zip(b).map(|(a, b)| a.wrapping_add(b)),
    );
}
