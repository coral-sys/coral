//! Tensors in host memory: what a client sends and what it gets back. The types are plain data;
//! [`of_u32s`] and [`words`] convert between integer words and their bytes.

/// A tensor with a name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamedTensorWire {
    /// The name.
    pub name: String,
    /// The tensor.
    pub data: TensorDataWire,
}

/// A tensor in host memory, its elements in row-major order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDataWire {
    /// The number format.
    pub codec: TensorCodecWire,
    /// The dimensions; none for a single element.
    pub shape: Vec<u64>,
    /// The bytes.
    pub bytes: Vec<u8>,
}

/// The number format of a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorCodecWire {
    /// Little-endian integer words.
    Int(IntKind),
    /// Any other format: its place in the deployment's codec table.
    Table(u64),
}

/// The integer type of a word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntKind {
    /// 8 bits, unsigned.
    U8,
    /// 32 bits, unsigned.
    U32,
    /// 32 bits, two's complement.
    I32,
    /// 64 bits, unsigned.
    U64,
    /// 64 bits, two's complement.
    I64,
}

/// The bytes of a word of `kind`.
fn width(kind: IntKind) -> usize {
    match kind {
        IntKind::U8 => 1,
        IntKind::U32 | IntKind::I32 => 4,
        IntKind::U64 | IntKind::I64 => 8,
    }
}

/// The word of `kind` that little-endian `cell` holds, of [`width`] bytes.
fn word(kind: IntKind, cell: &[u8]) -> i128 {
    let word = cell
        .iter()
        .rev()
        .fold(0u64, |w, b| (w << 8) | u64::from(*b));
    match kind {
        IntKind::U8 | IntKind::U32 | IntKind::U64 => i128::from(word),
        IntKind::I32 => i128::from(word as u32 as i32),
        IntKind::I64 => i128::from(word as i64),
    }
}

/// The `u32` words `w` as a tensor, along one axis.
pub fn of_u32s(w: &[u32]) -> TensorDataWire {
    // One allocation for all of them: a prompt may have a hundred thousand tokens.
    let mut bytes = vec![0; size_of_val(w)];
    for (cell, x) in bytes.chunks_exact_mut(4).zip(w) {
        cell.copy_from_slice(&x.to_le_bytes());
    }
    TensorDataWire {
        codec: TensorCodecWire::Int(IntKind::U32),
        shape: vec![w.len() as u64],
        bytes,
    }
}

/// The words of an integer tensor, in order. `None` for another format, and when the bytes are not
/// as many as the shape asks for.
pub fn words(t: &TensorDataWire) -> Option<impl ExactSizeIterator<Item = i128> + '_> {
    let TensorCodecWire::Int(kind) = t.codec else {
        return None;
    };
    // An empty axis makes the count 0, however large the others are.
    let count = match t.shape.contains(&0) {
        true => 0,
        false => t.shape.iter().try_fold(1u64, |n, d| n.checked_mul(*d))?,
    };
    let size = count.checked_mul(width(kind) as u64)?;
    (size == t.bytes.len() as u64).then(|| {
        t.bytes
            .chunks_exact(width(kind))
            .map(move |c| word(kind, c))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(kind: IntKind, bytes: &[u8]) -> Option<Vec<i128>> {
        let shape = vec![(bytes.len() / width(kind)) as u64];
        let t = TensorDataWire {
            codec: TensorCodecWire::Int(kind),
            shape,
            bytes: bytes.to_vec(),
        };
        words(&t).map(Iterator::collect)
    }

    #[test]
    fn words_round_trip() {
        let w = [0, 1, 255, 256, 65_536, 0x0102_0304, u32::MAX];
        let t = of_u32s(&w);
        assert_eq!(t.shape, [7]);
        assert!(words(&t).expect("integer words").eq(w.map(i128::from)));
        assert_eq!(words(&of_u32s(&[])).map(|w| w.len()), Some(0));
    }

    #[test]
    fn every_word_kind_reads_its_bytes_as_rust_does() {
        assert_eq!(read(IntKind::U8, &[7, 200]), Some(vec![7, 200]));
        assert_eq!(
            read(IntKind::U32, &u32::MAX.to_le_bytes()),
            Some(vec![u32::MAX.into()])
        );
        assert_eq!(read(IntKind::I32, &(-2i32).to_le_bytes()), Some(vec![-2]));
        assert_eq!(
            read(IntKind::I64, &i64::MIN.to_le_bytes()),
            Some(vec![i64::MIN.into()])
        );
        assert_eq!(
            read(IntKind::U64, &u64::MAX.to_le_bytes()),
            Some(vec![u64::MAX.into()])
        );
    }

    #[test]
    fn only_a_well_formed_integer_tensor_has_words() {
        let u32s = TensorCodecWire::Int(IntKind::U32);
        let len = |codec, shape: &[u64], bytes: usize| {
            words(&TensorDataWire {
                codec,
                shape: shape.to_vec(),
                bytes: vec![0; bytes],
            })
            .map(|w| w.len())
        };
        assert_eq!(len(TensorCodecWire::Table(0), &[2], 8), None);
        assert_eq!(
            (
                len(u32s, &[2], 8),
                len(u32s, &[2], 7),
                len(u32s, &[3], 8),
                len(u32s, &[1], 8)
            ),
            (Some(2), None, None, None)
        );
        assert_eq!(
            (
                len(u32s, &[], 4),
                len(u32s, &[2, 3], 24),
                len(u32s, &[0], 0)
            ),
            (Some(1), Some(6), Some(0))
        );
        let big = 1 << 40;
        assert_eq!(
            (
                len(u32s, &[big, big], 0),
                len(u32s, &[big, big, 0], 0),
                len(u32s, &[1 << 62], 0)
            ),
            (None, Some(0), None)
        );
    }
}
