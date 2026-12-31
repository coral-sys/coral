//! Tests of the `coral.simt/*` launch kinds: every key parses back into the launch it was built
//! from (for a BLASLt pick, one read from a committed manifest), and each malformed or unknown key
//! is refused with its own reason.

use super::*;
use crate::launch_digest::KeyWord;
use crate::layout::{check_by_value, StructBytes};
use crate::lt::lines::lt_family;
use coral_kernel_manifest::{family_spans, parse_manifest};

/// A struct of a number, padding, a pointer, bytes the kernel never reads, and a tensor map over
/// the launch's rows (argument 0).
fn by_value(param: u32) -> ByValue {
    let span = |at, bytes, run| ByteRun { at, bytes, run };
    let spans = vec![
        span(0, 4, Holds::Number),
        span(4, 4, Holds::Pad),
        span(
            8,
            8,
            Holds::Pointer {
                near: false,
                multiple: 16,
            },
        ),
        span(16, 48, Holds::Unread),
        span(64, 128, Holds::Map),
    ];
    let steps = vec![
        SizeExpr::Arg(0),
        SizeExpr::Constant(2048),
        SizeExpr::CeilDiv(0, 4),
        SizeExpr::Times(1, 2),
        SizeExpr::Constant(128),
        SizeExpr::Least(0, 4),
    ];
    let map = Map {
        elem: 9,
        dims: vec![1, 0],
        strides: vec![3],
        tile: vec![4, 5],
        swizzle: 3,
        l2: 2,
        fill: 0,
        written: false,
    };
    ByValue {
        param,
        fields: StructBytes { bytes: 192, spans },
        steps,
        maps: vec![map],
    }
}

fn kernel() -> KernelCode {
    KernelCode {
        symbol: "attention_fwd".into(),
        smem: 1024,
        cluster: [1, 1, 1],
        attrs: vec![(1, 0), (7, 3)],
        tma: vec![by_value(3), by_value(5)],
    }
}

fn coll() -> CollCode {
    CollCode {
        op: 0,
        dtype: 9,
        world: 2,
        peers: vec![],
        env: vec![
            ("NCCL_ALGO".into(), None),
            ("NCCL_IB_DISABLE".into(), Some("1".into())),
        ],
    }
}

/// A committed hipBLASLt pick, read from its manifest.
fn pick() -> (crate::lt::LtProblem, crate::lt::LtConfig) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../kernels/mi210/kernels/hipblaslt/manifests/lt_l31_tp1_down_m1_8c4e3458.manifest",
    );
    let bytes = std::fs::read(path).expect("manifest");
    let m = parse_manifest(&bytes).expect("parses");
    let spans = family_spans(&m, &bytes).expect("spans");
    lt_family(&bytes, &spans).expect("reads")
}

#[test]
fn every_kind_reads_back_as_its_launch() {
    assert_eq!(
        validate(&kernel_code_key(&kernel())),
        Ok(SimtLaunch::KernelCode(kernel()))
    );
    let (p, c) = pick();
    let k = blaslt_key(&p, &c);
    assert_eq!(
        k.words[0],
        KeyWord::Bytes(c.algo.data.iter().flat_map(|x| x.to_le_bytes()).collect())
    );
    assert_eq!(validate(&k), Ok(SimtLaunch::Blaslt(p, c)));
    assert_eq!(
        validate(&coll_code_key(&coll())),
        Ok(SimtLaunch::CollCode(coll()))
    );
}

#[test]
fn each_malformed_or_unknown_key_is_refused() {
    let with = |k: LaunchKey, f: &dyn Fn(&mut LaunchKey)| {
        let mut k = k;
        f(&mut k);
        k
    };
    let kk = || kernel_code_key(&kernel());
    let (p, c) = pick();
    let bk = || blaslt_key(&p, &c);
    let ck = || coll_code_key(&coll());
    let edit_kernel = |f: fn(&mut KernelCode)| {
        let mut k = kernel();
        f(&mut k);
        kernel_code_key(&k)
    };
    let edit_coll = |f: fn(&mut CollCode)| {
        let mut k = coll();
        f(&mut k);
        coll_code_key(&k)
    };
    let cases: Vec<(&str, LaunchKey, KindRefusal)> = vec![
        (
            "another owner's kind",
            with(kk(), &|k| k.kind = "coral.cpu/kernel".into()),
            KindRefusal::Unknown,
        ),
        (
            "a kernel word missing",
            with(kk(), &|k| drop(k.words.pop())),
            KindRefusal::Words,
        ),
        (
            "a collective word extra",
            with(ck(), &|k| k.words.push(KeyWord::Nat(0))),
            KindRefusal::Words,
        ),
        (
            "a kernel word extra",
            with(kk(), &|k| k.words.push(KeyWord::Nat(0))),
            KindRefusal::Words,
        ),
        (
            "a kernel symbol as a number",
            with(kk(), &|k| k.words[0] = KeyWord::Nat(1)),
            KindRefusal::Words,
        ),
        (
            "a count of structs past the words",
            with(kk(), &|k| k.words[10] = KeyWord::Nat(99)),
            KindRefusal::Words,
        ),
        (
            "an empty symbol",
            edit_kernel(|k| k.symbol.clear()),
            KindRefusal::KernelShape,
        ),
        (
            "a zero cluster dimension",
            edit_kernel(|k| k.cluster[2] = 0),
            KindRefusal::KernelShape,
        ),
        (
            "unsorted attributes",
            edit_kernel(|k| k.attrs.swap(0, 1)),
            KindRefusal::KernelLists,
        ),
        (
            "two structs in one parameter",
            edit_kernel(|k| k.tma[1].param = 3),
            KindRefusal::KernelLists,
        ),
        (
            "a struct with a byte in no run",
            edit_kernel(|k| {
                k.tma[0].fields.spans.remove(1);
            }),
            KindRefusal::KernelLists,
        ),
        (
            "an address of the backend's own",
            edit_kernel(|k| {
                k.tma[0].fields.spans[2].run = Holds::Owned {
                    role: OwnedRole::Table,
                }
            }),
            KindRefusal::KernelLists,
        ),
        (
            "a tensor map that no run holds",
            edit_kernel(|k| k.tma[0].fields.spans[4].run = Holds::Pad),
            KindRefusal::KernelLists,
        ),
        (
            "a pointer that is a multiple of 0",
            with(kk(), &|k| k.words[23] = KeyWord::Nat(0)),
            KindRefusal::KernelLists,
        ),
        (
            "a pointer that is a multiple of 3",
            with(kk(), &|k| k.words[23] = KeyWord::Nat(3)),
            KindRefusal::KernelLists,
        ),
        (
            "an unknown run",
            with(kk(), &|k| k.words[16] = KeyWord::Nat(7)),
            KindRefusal::Words,
        ),
        (
            "a pointer whose index has neither 32 bits nor 64",
            with(kk(), &|k| k.words[24] = KeyWord::Nat(2)),
            KindRefusal::Words,
        ),
        (
            "a tile of one size too few",
            edit_kernel(|k| {
                k.tma[0].maps[0].tile.pop();
            }),
            KindRefusal::Words,
        ),
        (
            "six dimensions",
            edit_kernel(|k| {
                let m = &mut k.tma[0].maps[0];
                (m.dims, m.strides, m.tile) = (vec![1; 6], vec![3; 5], vec![4; 6]);
            }),
            KindRefusal::KernelLists,
        ),
        (
            "a short algorithm",
            with(bk(), &|k| k.words[0] = KeyWord::Bytes(vec![0; 63])),
            KindRefusal::Words,
        ),
        (
            "an unknown axis code",
            with(bk(), &|k| k.words[10] = KeyWord::Nat(3)),
            KindRefusal::Words,
        ),
        (
            "a signed workspace",
            with(bk(), &|k| {
                let last = k.words.len() - 1;
                k.words[last] = KeyWord::Int(0);
            }),
            KindRefusal::Words,
        ),
        (
            "a batch of none",
            with(bk(), &|k| k.words[26] = KeyWord::Nat(0)),
            KindRefusal::Batch,
        ),
        (
            "one batch with a stride",
            with(bk(), &|k| k.words[27] = KeyWord::Nat(8)),
            KindRefusal::Batch,
        ),
        (
            "an unset value as text kind",
            with(ck(), &|k| k.words[6] = KeyWord::Nat(0)),
            KindRefusal::Words,
        ),
        (
            "a world of one",
            edit_coll(|c| c.world = 1),
            KindRefusal::CollShape,
        ),
        (
            "a peer outside the world",
            edit_coll(|c| c.peers = vec![2]),
            KindRefusal::CollShape,
        ),
        (
            "a pair on one rank",
            edit_coll(|c| c.peers = vec![1, 1]),
            KindRefusal::CollShape,
        ),
        (
            "an unsorted environment",
            edit_coll(|c| c.env.swap(0, 1)),
            KindRefusal::Env,
        ),
        (
            "an empty variable name",
            edit_coll(|c| c.env[0].0.clear()),
            KindRefusal::Env,
        ),
    ];
    for (what, k, want) in cases {
        assert_eq!(validate(&k).err(), Some(want), "{what}");
    }
}

/// Another symbol or other shared memory gives a kernel another key, and another value in the
/// environment a collective: one object may hold two kernels, and one library runs under two
/// settings.
#[test]
fn a_symbol_the_shared_memory_and_the_environment_are_in_the_key() {
    let k = kernel_code_key(&kernel());
    assert_ne!(
        kernel_code_key(&KernelCode {
            symbol: "attention_fwd_mla".into(),
            ..kernel()
        }),
        k
    );
    assert_ne!(
        kernel_code_key(&KernelCode {
            smem: 2048,
            ..kernel()
        }),
        k
    );
    let mut other = coll();
    other.env[1].1 = Some("0".into());
    assert_ne!(coll_code_key(&other), coll_code_key(&coll()));
}

/// **Every fact of a parameter passed by value is in the key that the launch digest hashes**: each
/// edit of such a parameter gives another key, and no two edits give the same one. The key of a
/// kernel without such parameters ends with their count, 0.
#[test]
fn every_fact_of_a_struct_is_in_the_key() {
    type Edit = fn(&mut ByValue);
    let edits: Vec<Edit> = vec![
        |b| b.param = 4,
        |b| b.fields.bytes = 256,
        |b| b.fields.spans[0].at = 1,
        |b| b.fields.spans[1].bytes = 5,
        |b| b.fields.spans[1].run = Holds::Unread,
        |b| b.fields.spans[3].run = Holds::Pad,
        |b| b.fields.spans[0].run = Holds::Map,
        |b| b.fields.spans[0].run = Holds::Flag,
        |b| {
            b.fields.spans[2].run = Holds::Owned {
                role: OwnedRole::Table,
            }
        },
        |b| {
            b.fields.spans[2].run = Holds::Owned {
                role: OwnedRole::Flags,
            }
        },
        |b| b.fields.spans[2].run = Holds::Number,
        |b| {
            b.fields.spans[2].run = Holds::Pointer {
                near: false,
                multiple: 8,
            }
        },
        |b| {
            b.fields.spans[2].run = Holds::Pointer {
                near: true,
                multiple: 16,
            }
        },
        |b| {
            b.fields.spans[0].run = Holds::Pointer {
                near: false,
                multiple: 16,
            }
        },
        |b| {
            b.fields.spans.pop();
        },
        |b| b.steps[0] = SizeExpr::Arg(1),
        |b| b.steps[0] = SizeExpr::Constant(0),
        |b| b.steps[1] = SizeExpr::Constant(2049),
        |b| b.steps[2] = SizeExpr::CeilDiv(0, 8),
        |b| b.steps[2] = SizeExpr::CeilDiv(1, 4),
        |b| b.steps[3] = SizeExpr::Times(2, 1),
        |b| b.steps[3] = SizeExpr::Least(1, 2),
        |b| {
            b.steps.pop();
        },
        |b| b.maps[0].elem = 6,
        |b| b.maps[0].dims.swap(0, 1),
        |b| b.maps[0].strides[0] = 2,
        |b| b.maps[0].tile.swap(0, 1),
        |b| b.maps[0].swizzle = 4,
        |b| b.maps[0].l2 = 1,
        |b| b.maps[0].fill = 1,
        |b| b.maps[0].written = true,
        |b| (b.maps[0].dims, b.maps[0].strides, b.maps[0].tile) = (vec![1], vec![], vec![4]),
        |b| drop(b.maps.pop()),
    ];
    let key = |b: ByValue| {
        kernel_code_key(&KernelCode {
            tma: vec![b],
            ..kernel()
        })
    };
    let mut keys = vec![key(by_value(3))];
    keys.extend(edits.iter().map(|f| {
        let mut b = by_value(3);
        f(&mut b);
        key(b)
    }));
    for (i, k) in keys.iter().enumerate() {
        assert!(
            !keys[..i].contains(k),
            "edit {i} gives a key that is there already"
        );
    }
    let none = kernel_code_key(&KernelCode {
        tma: vec![],
        ..kernel()
    });
    let words = [1024, 1, 1, 1, 2, 1, 0, 7, 3, 0].map(KeyWord::Nat);
    assert_eq!(
        none.words[1..],
        words,
        "the words of a kernel that takes nothing by value"
    );
}

// ---------------------------------------------------------------- The reader
// A key that reads back as the launch it was made from is the key of no other launch.

/// **A parsed `coral.simt/*` launch.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SimtLaunch {
    /// A code object's launch facts without grid and block.
    KernelCode(KernelCode),
    /// A BLASLt pick: its product and its configuration.
    Blaslt(LtProblem, LtConfig),
    /// A collective's facts without its count.
    CollCode(CollCode),
}

/// **Why a launch key is refused.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KindRefusal {
    /// This backend does not own the kind.
    Unknown,
    /// The words are not the kind's sequence (a missing, extra or mistyped word).
    Words,
    /// A kernel's symbol is empty, or a cluster dimension is 0.
    KernelShape,
    /// A kernel's attributes or its parameters passed by value are not strictly sorted, a
    /// parameter's bytes are not each in one run, a tensor map's lists do not fit its rank (1 to 5
    /// dimensions, `rank - 1` strides, one tile size a dimension), a pointer's multiple does not
    /// divide 256, or a kernel takes an address of the backend's own.
    KernelLists,
    /// A pick's batch count is 0, or a batch of one has strides.
    Batch,
    /// A collective's world is below 2, a peer is outside the world, there are over
    /// two peers, or a pair names one rank twice.
    CollShape,
    /// A collective's environment is not strictly sorted by name, or a name is empty.
    Env,
}

/// A reader of a kind's word sequence.
struct Words<'a>(std::slice::Iter<'a, KeyWord>);

impl Words<'_> {
    fn next(&mut self) -> Result<&KeyWord, KindRefusal> {
        self.0.next().ok_or(KindRefusal::Words)
    }
    fn nat(&mut self) -> Result<u64, KindRefusal> {
        match self.next()? {
            KeyWord::Nat(x) => Ok(*x),
            _ => Err(KindRefusal::Words),
        }
    }
    /// A number, then the word 0 that fills a form with one number only.
    fn nat_then_0(&mut self) -> Result<u64, KindRefusal> {
        let x = self.nat()?;
        if self.nat()? == 0 {
            Ok(x)
        } else {
            Err(KindRefusal::Words)
        }
    }
    fn small<T: TryFrom<u64>>(&mut self) -> Result<T, KindRefusal> {
        T::try_from(self.nat()?).map_err(|_| KindRefusal::Words)
    }
    fn int32(&mut self) -> Result<i32, KindRefusal> {
        match self.next()? {
            KeyWord::Int(x) => i32::try_from(*x).map_err(|_| KindRefusal::Words),
            _ => Err(KindRefusal::Words),
        }
    }
    fn text(&mut self) -> Result<String, KindRefusal> {
        match self.next()? {
            KeyWord::Text(t) => String::from_utf8(t.clone()).map_err(|_| KindRefusal::Words),
            _ => Err(KindRefusal::Words),
        }
    }
    fn smalls<T: TryFrom<u64>>(&mut self, k: usize) -> Result<Vec<T>, KindRefusal> {
        (0..k).map(|_| self.small()).collect()
    }
    fn count(&mut self) -> Result<usize, KindRefusal> {
        let k: usize = self.small()?;
        // A count can never exceed the words that are left.
        if k > self.0.len() {
            return Err(KindRefusal::Words);
        }
        Ok(k)
    }
    fn done(mut self) -> Result<(), KindRefusal> {
        if self.0.next().is_some() {
            return Err(KindRefusal::Words);
        }
        Ok(())
    }
}

fn arr3<T: Copy>(v: &[T]) -> [T; 3] {
    [v[0], v[1], v[2]]
}

fn parse_kernel_code(mut w: Words<'_>) -> Result<KernelCode, KindRefusal> {
    let symbol = w.text()?;
    let smem = w.small()?;
    let cluster = arr3(&w.smalls::<u32>(3)?);
    let na = w.count()?;
    let attrs = (0..na)
        .map(|_| Ok((w.small()?, w.nat()?)))
        .collect::<Result<_, _>>()?;
    let nt = w.count()?;
    let tma = (0..nt)
        .map(|_| parse_by_value(&mut w))
        .collect::<Result<_, _>>()?;
    w.done()?;
    Ok(KernelCode {
        symbol,
        smem,
        cluster,
        attrs,
        tma,
    })
}

fn parse_bool(w: &mut Words<'_>) -> Result<bool, KindRefusal> {
    match w.nat()? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(KindRefusal::Words),
    }
}

fn parse_role(w: &mut Words<'_>) -> Result<OwnedRole, KindRefusal> {
    Ok(match w.nat()? {
        0 => OwnedRole::Table,
        1 => OwnedRole::Buffer,
        2 => OwnedRole::Multicast,
        3 => OwnedRole::Flags,
        _ => return Err(KindRefusal::Words),
    })
}

/// The words of `by_value_words`, read back.
fn parse_by_value(w: &mut Words<'_>) -> Result<ByValue, KindRefusal> {
    let (param, bytes, spans) = (w.small()?, w.small()?, w.count()?);
    let span = |w: &mut Words<'_>| {
        let (at, bytes) = (w.small()?, w.small()?);
        let run = match w.nat()? {
            0 => Holds::Number,
            1 => Holds::Map,
            2 => Holds::Pad,
            3 => Holds::Unread,
            4 => Holds::Flag,
            5 => {
                let multiple = w.nat()?;
                let near = parse_bool(w)?;
                Holds::Pointer { near, multiple }
            }
            6 => Holds::Owned {
                role: parse_role(w)?,
            },
            _ => return Err(KindRefusal::Words),
        };
        Ok(ByteRun { at, bytes, run })
    };
    let spans = (0..spans).map(|_| span(w)).collect::<Result<_, _>>()?;
    let step = |w: &mut Words<'_>| {
        Ok(match w.nat()? {
            0 => SizeExpr::Constant(w.nat_then_0()?),
            1 => SizeExpr::Arg(u32::try_from(w.nat_then_0()?).map_err(|_| KindRefusal::Words)?),
            2 => SizeExpr::Times(w.small()?, w.small()?),
            3 => SizeExpr::CeilDiv(w.small()?, w.nat()?),
            4 => SizeExpr::Least(w.small()?, w.small()?),
            _ => return Err(KindRefusal::Words),
        })
    };
    let steps = w.count()?;
    let steps = (0..steps).map(|_| step(w)).collect::<Result<_, _>>()?;
    let map = |w: &mut Words<'_>| {
        let (elem, rank) = (w.small()?, w.count()?);
        let (dims, strides, tile) = (
            w.smalls(rank)?,
            w.smalls(rank.saturating_sub(1))?,
            w.smalls(rank)?,
        );
        Ok(Map {
            elem,
            dims,
            strides,
            tile,
            swizzle: w.small()?,
            l2: w.small()?,
            fill: w.small()?,
            written: parse_bool(w)?,
        })
    };
    let maps = w.count()?;
    let maps = (0..maps).map(|_| map(w)).collect::<Result<_, _>>()?;
    Ok(ByValue {
        param,
        fields: StructBytes { bytes, spans },
        steps,
        maps,
    })
}

fn parse_blaslt(mut w: Words<'_>) -> Result<(LtProblem, LtConfig), KindRefusal> {
    use crate::lt::{LtAlgo, LtBatch, LtOp};
    let KeyWord::Bytes(algo) = w.next()? else {
        return Err(KindRefusal::Words);
    };
    let algo: [u8; 64] = algo.as_slice().try_into().map_err(|_| KindRefusal::Words)?;
    let mut data = [0u64; 8];
    for (i, d) in data.iter_mut().enumerate() {
        *d = u64::from_le_bytes(
            algo[8 * i..8 * i + 8]
                .try_into()
                .map_err(|_| KindRefusal::Words)?,
        );
    }
    let op = LtOp {
        compute: w.int32()?,
        scale: w.int32()?,
        trans_a: w.int32()?,
        trans_b: w.int32()?,
        beta: w.small()?,
    };
    let mut mats = Vec::with_capacity(4);
    for _ in 0..4 {
        let (dtype, rows, cols, ld) = (w.int32()?, w.nat()?, w.nat()?, w.nat()?);
        let m_axis = match w.nat()? {
            0 => LtAxis::Fixed,
            1 => LtAxis::Rows,
            2 => LtAxis::Cols,
            _ => return Err(KindRefusal::Words),
        };
        mats.push(LtMatrix {
            dtype,
            rows,
            cols,
            ld,
            m_axis,
        });
    }
    let batch = LtBatch {
        count: w.small()?,
        stride_a: w.nat()?,
        stride_b: w.nat()?,
        stride_c: w.nat()?,
        stride_d: w.nat()?,
    };
    let workspace_max = w.nat()?;
    w.done()?;
    let [a, b, c, d]: [LtMatrix; 4] = mats.try_into().map_err(|_| KindRefusal::Words)?;
    Ok((
        LtProblem {
            op,
            a,
            b,
            c,
            d,
            batch,
        },
        LtConfig {
            algo: LtAlgo { data },
            workspace_max,
        },
    ))
}

fn parse_coll_code(mut w: Words<'_>) -> Result<CollCode, KindRefusal> {
    let (op, dtype, world) = (w.small()?, w.small()?, w.small()?);
    let np = w.count()?;
    let peers = w.smalls(np)?;
    let ne = w.count()?;
    let mut env = Vec::with_capacity(ne);
    for _ in 0..ne {
        let name = w.text()?;
        let value = match w.next()? {
            KeyWord::Absent => None,
            KeyWord::Text(t) => Some(String::from_utf8(t.clone()).map_err(|_| KindRefusal::Words)?),
            _ => return Err(KindRefusal::Words),
        };
        env.push((name, value));
    }
    w.done()?;
    Ok(CollCode {
        op,
        dtype,
        world,
        peers,
        env,
    })
}

/// **Read a `coral.simt/*` launch key back into its launch.**
///
/// # Errors
/// [`KindRefusal::Unknown`] for a kind this backend does not own; [`KindRefusal::Words`] for words
/// that are not the kind's sequence.
pub fn parse(k: &LaunchKey) -> Result<SimtLaunch, KindRefusal> {
    let w = Words(k.words.iter());
    match k.kind.as_str() {
        KERNEL_CODE => parse_kernel_code(w).map(SimtLaunch::KernelCode),
        BLASLT => parse_blaslt(w).map(|(p, c)| SimtLaunch::Blaslt(p, c)),
        COLL_CODE => parse_coll_code(w).map(SimtLaunch::CollCode),
        _ => Err(KindRefusal::Unknown),
    }
}

/// A collective's rules: a world of 2 or more, at most two peers, each inside it
/// and not one rank twice, and the environment strictly sorted by nonempty names.
fn coll_code_ok(c: &CollCode) -> Result<(), KindRefusal> {
    let peers_ok = c.peers.len() <= 2
        && c.peers.iter().all(|p| *p < c.world)
        && !(c.peers.len() == 2 && c.peers[0] == c.peers[1]);
    if c.world < 2 || !peers_ok {
        return Err(KindRefusal::CollShape);
    }
    if !strictly_sorted(&c.env, |e| e.0.clone()) || c.env.iter().any(|e| e.0.is_empty()) {
        return Err(KindRefusal::Env);
    }
    Ok(())
}

fn strictly_sorted<T, K: Ord>(xs: &[T], key: impl Fn(&T) -> K) -> bool {
    xs.windows(2).all(|w| key(&w[0]) < key(&w[1]))
}

/// A kernel's lists: attributes and parameters passed by value strictly sorted, each such parameter
/// whole ([`check_by_value`]), each tensor map of 1 to 5 dimensions with `rank - 1` strides and one
/// tile size a dimension, and each pointer's multiple a divisor of 256.
fn lists_ok(attrs: &[(u32, u64)], tma: &[ByValue]) -> bool {
    let map_ok = |m: &Map| {
        let rank = m.dims.len();
        (1..=5).contains(&rank) && m.strides.len() == rank - 1 && m.tile.len() == rank
    };
    let multiple_ok = |r: &ByteRun| match r.run {
        Holds::Pointer { multiple, .. } => multiple > 0 && 256 % multiple == 0,
        _ => true,
    };
    strictly_sorted(attrs, |a| a.0)
        && strictly_sorted(tma, |b| b.param)
        && tma.iter().all(|b| {
            check_by_value(b) && b.maps.iter().all(map_ok) && b.fields.spans.iter().all(multiple_ok)
        })
}

/// [`parse`], then each kind's rules (see [`KindRefusal`]): what a key that was made from a launch
/// of ours keeps.
///
/// # Errors
/// The first refusal.
pub fn validate(k: &LaunchKey) -> Result<SimtLaunch, KindRefusal> {
    let launch = parse(k)?;
    match &launch {
        SimtLaunch::KernelCode(k) => {
            if k.symbol.is_empty() || k.cluster.contains(&0) {
                return Err(KindRefusal::KernelShape);
            }
            if !lists_ok(&k.attrs, &k.tma)
                || k.tma
                    .iter()
                    .flat_map(|b| &b.fields.spans)
                    .any(|s| matches!(s.run, Holds::Owned { .. }))
            {
                return Err(KindRefusal::KernelLists);
            }
        }
        SimtLaunch::Blaslt(p, _) => {
            let b = &p.batch;
            if b.count == 0
                || (b.count == 1 && [b.stride_a, b.stride_b, b.stride_c, b.stride_d] != [0; 4])
            {
                return Err(KindRefusal::Batch);
            }
        }
        SimtLaunch::CollCode(c) => coll_code_ok(c)?,
    }
    Ok(launch)
}
