//! `coral/feed-word` on the simulated device's memory: whatever the leaf and the kept tokens hold,
//! each row stores a token of the vocabulary, and a row that the host feeds loads neither its
//! entry's number nor a kept token.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_cpu_kernels::{codes, table};
use coral_simulated_driver::device::{ArgKind, DeviceMem, KernelArg, OutOfRange};

const VOCAB: i64 = 100;

/// The tokens stored for rows of (leaf, has, src), when the last sampler wrote `last`.
fn run(rows: &[(i32, i32, i32)], last: &[i64]) -> Result<Vec<i64>, OutOfRange> {
    let mut mem = DeviceMem::new();
    let mut put = |bytes: Vec<u8>| {
        let at = mem.alloc(bytes.len()).expect("room");
        mem.write(at, &bytes).map(|()| at)
    };
    let ints = |f: fn(&(i32, i32, i32)) -> i32| {
        rows.iter()
            .flat_map(|r| f(r).to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let leaf = put(ints(|r| r.0))?;
    let kept = put(last.iter().flat_map(|x| x.to_le_bytes()).collect())?;
    let out = put(vec![0xff; 8 * rows.len()])?;
    let (has, src) = (put(ints(|r| r.1))?, put(ints(|r| r.2))?);
    let arg = |kind, word| KernelArg {
        kind,
        word,
        width: 8,
    };
    let mut args: Vec<KernelArg> = [leaf, kept, out, has, src]
        .map(|at| arg(ArgKind::Ptr, at))
        .into();
    args.push(arg(ArgKind::Scalar, VOCAB as u64));
    let code = codes()
        .find(|c| c.name == "feed_token")
        .expect("the kernel");
    let table = table().expect("distinct digests");
    let kernel = table.get(&code.digest()).expect("its function");
    kernel([rows.len() as u32, 1, 1], [1; 3], &args, &mut mem)?;
    let bytes = mem.read(out, 8 * rows.len())?;
    Ok(bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect())
}

#[test]
fn a_row_takes_the_kept_token_or_the_leafs() {
    let rows = [(7, 0, 0), (-1, 1, 2), (-1, 1, 0), (9, 0, 1), (-1, 1, 2)];
    assert_eq!(run(&rows, &[11, 12, 13]), Ok(vec![7, 13, 11, 9, 13]));
}

#[test]
fn every_stored_token_is_in_the_vocabulary() {
    // A pick that marks no choice, both ends, and a number whose low 32 bits are a token: 0 in each
    // case but the vocabulary's last token.
    let last = [
        -2,
        -1,
        0,
        VOCAB - 1,
        VOCAB,
        (1 << 32) + 5,
        i64::MIN,
        i64::MAX,
    ];
    let rows: Vec<_> = (0..last.len() as i32).map(|i| (-1, 1, i)).collect();
    assert_eq!(run(&rows, &last), Ok(vec![0, 0, 0, VOCAB - 1, 0, 0, 0, 0]));
    assert_eq!(
        run(
            &[(-1, 0, 0), (100, 0, 0), (i32::MAX, 0, 0), (99, 0, 0)],
            &[5]
        ),
        Ok(vec![0, 0, 0, 99])
    );
}

/// Control: a row that the device feeds from past the kept tokens, or from before them, is an
/// error, so the two tests above would see such a load in a row that the host feeds.
#[test]
fn a_row_the_host_feeds_loads_no_kept_token() {
    for src in [-1, i32::MIN, 1 << 20] {
        assert_eq!(run(&[(3, 0, src)], &[11]), Ok(vec![3]));
        assert_eq!(run(&[(3, 1, src)], &[11]), Err(OutOfRange));
    }
}
