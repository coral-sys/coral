//! A served program's step, as a program file: the device regions, the metadata fields and every
//! launch of one step class in program order (kernels, hipBLASLt products, RCCL collectives). The
//! file comes from a frozen lowered dump of a served build; the probe captures the whole step as
//! one graph.
//!
//! Line forms: `program <mode> rank <r> world <w> class <c> rows <n> tokens <t> len <l> picks <p>`,
//! `region <index> <kind> <bytes>`, `meta <field> <kind> <offset> <bytes> <elem_bytes>`,
//! `call <entry> <gx>,<gy>,<gz> <words>` (words joined by `;`: `c:<value>`,
//! `b:<region>:<offset>:<bytes>`, `m:<field>:<offset>:<bytes>`, `null`), and `upload`/`readback`
//! lines, which the probe ignores (it writes the metadata itself, before every run).

use std::collections::BTreeMap;

use crate::manifest::Manifest;

/// One launch word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word {
    /// A scalar.
    C(i64),
    /// A range of a region.
    B {
        /// Region index.
        region: u32,
        /// Byte offset.
        off: u64,
        /// Bytes.
        bytes: u64,
    },
    /// A range of a metadata field (inside the metadata region).
    M {
        /// Field index.
        field: u32,
        /// Byte offset inside the field.
        off: u64,
        /// Bytes.
        bytes: u64,
    },
    /// A null pointer.
    Null,
}

/// What a call is ([`kind_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A code-object kernel.
    Kernel,
    /// A hipBLASLt product at a pinned pick.
    HipBlasLt,
    /// RCCL all-reduce sum, in place.
    AllReduce,
    /// RCCL all-gather.
    AllGather,
}

/// One call of the step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Call {
    /// The entry (manifest name, or the collective's name).
    pub entry: String,
    /// Its kind.
    pub kind: Kind,
    /// The grid (kernels).
    pub grid: [u32; 3],
    /// The words.
    pub words: Vec<Word>,
}

/// A metadata field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field {
    /// Its kind (`TokenIds`, `Positions`, ...; parameters stripped).
    pub kind: String,
    /// Byte offset in the metadata region.
    pub offset: u64,
    /// Bytes.
    pub bytes: u64,
    /// Bytes per element.
    pub elem: u64,
}

/// A program: one rank's step of one class.
#[derive(Clone, Debug, Default)]
pub struct Program {
    /// Rank and world.
    pub rank: usize,
    /// World size.
    pub world: usize,
    /// The step class's rows (= requests and tokens in a decode class).
    pub rows: usize,
    /// Tokens of the class.
    pub tokens: usize,
    /// Region bytes, by index, and each region's kind.
    pub regions: BTreeMap<u32, (String, u64)>,
    /// Metadata fields, by index.
    pub meta: BTreeMap<u32, Field>,
    /// The calls, in program order.
    pub calls: Vec<Call>,
}

fn num<T: std::str::FromStr>(s: &str, what: &str) -> Result<T, String> {
    s.parse().map_err(|_| format!("{what}: not a number: {s}"))
}

/// Parse one word.
pub fn word(s: &str) -> Result<Word, String> {
    let p: Vec<&str> = s.split(':').collect();
    match p.as_slice() {
        ["null"] => Ok(Word::Null),
        ["c", v] => Ok(Word::C(num(v, "c")?)),
        ["b", r, o, n] => Ok(Word::B {
            region: num(r, "region")?,
            off: num(o, "offset")?,
            bytes: num(n, "bytes")?,
        }),
        ["m", f, o, n] => Ok(Word::M {
            field: num(f, "field")?,
            off: num(o, "offset")?,
            bytes: num(n, "bytes")?,
        }),
        _ => Err(format!("bad word {s}")),
    }
}

/// What the call of `entry` is on `world` GPUs. A name that begins with `rccl_` is a collective's;
/// which one it is says the `family coll` line of its manifest, which `manifest_of` reads, and that
/// line has to be of `world` ranks and of bf16, the one type that the probe calls.
fn kind_of(entry: &str, world: usize, manifest_of: &ManifestOf<'_>) -> Result<Kind, String> {
    if entry.starts_with("lt_") {
        return Ok(Kind::HipBlasLt);
    }
    if !entry.starts_with("rccl_") {
        return Ok(Kind::Kernel);
    }
    let said: Vec<String> = manifest_of(entry)?
        .family
        .iter()
        .map(|words| words.join(" "))
        .collect();
    [
        ("all-reduce-sum", Kind::AllReduce),
        ("all-gather", Kind::AllGather),
    ]
    .into_iter()
    .find_map(|(call, kind)| (said == [format!("coll {call} {world} bf16")]).then_some(kind))
    .ok_or_else(|| {
        format!("{entry}: its manifest says {said:?}, no sum or gather of bf16 over {world} ranks")
    })
}

/// What reads the manifest of a collective, by its entry.
pub type ManifestOf<'a> = dyn Fn(&str) -> Result<Manifest, String> + 'a;

/// Parse a program file; `manifest_of` reads the manifest of a collective that it calls.
pub fn parse(text: &str, manifest_of: &ManifestOf<'_>) -> Result<Program, String> {
    let mut p = Program::default();
    for (n, line) in text.lines().enumerate() {
        let w: Vec<&str> = line.split_whitespace().collect();
        let at = |e: String| format!("line {}: {e}", n + 1);
        match w.as_slice() {
            [] => {}
            [c, ..] if c.starts_with('#') => {}
            ["program", _mode, "rank", r, "world", wo, "class", _c, "rows", rows, "tokens", t, ..] =>
            {
                p.rank = num(r, "rank").map_err(at)?;
                p.world = num(wo, "world").map_err(at)?;
                p.rows = num(rows, "rows").map_err(at)?;
                p.tokens = num(t, "tokens").map_err(at)?;
            }
            ["region", i, kind, b] => {
                p.regions.insert(
                    num(i, "region").map_err(at)?,
                    ((*kind).to_string(), num(b, "bytes").map_err(at)?),
                );
            }
            ["meta", i, kind, off, b, e] => {
                let kind = kind.split('{').next().unwrap_or(kind).to_string();
                let f = Field {
                    kind,
                    offset: num(off, "offset").map_err(at)?,
                    bytes: num(b, "bytes").map_err(at)?,
                    elem: num(e, "elem").map_err(at)?,
                };
                p.meta.insert(num(i, "field").map_err(at)?, f);
            }
            ["call", entry, grid, words] => {
                let g: Vec<u32> = grid
                    .split(',')
                    .map(|x| num(x, "grid"))
                    .collect::<Result<_, _>>()
                    .map_err(at)?;
                let [x, y, z] = g.as_slice() else {
                    return Err(at("grid needs three numbers".into()));
                };
                let words = words
                    .split(';')
                    .map(word)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(at)?;
                let kind = kind_of(entry, p.world, manifest_of).map_err(at)?;
                p.calls.push(Call {
                    entry: (*entry).to_string(),
                    kind,
                    grid: [*x, *y, *z],
                    words,
                });
            }
            ["upload" | "readback", _] => {}
            _ => return Err(at(format!("unknown line: {line}"))),
        }
    }
    if p.world == 0 || p.rows == 0 || p.calls.is_empty() {
        return Err("no program header or no calls".into());
    }
    Ok(p)
}

/// One kernel argument, resolved against the manifest's parameter types.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arg {
    /// A pointer word (region or metadata range).
    Ptr(Word),
    /// A null pointer.
    Null,
    /// An 8-byte integer.
    I64(i64),
    /// A 4-byte integer.
    I32(i32),
    /// A 4-byte float, as its bits.
    F32(u32),
}

/// The metadata region's index (the region of kind `Meta`).
pub fn meta_region(p: &Program) -> Option<u32> {
    p.regions
        .iter()
        .find(|(_, (k, _))| k == "Meta")
        .map(|(i, _)| *i)
}

impl Program {
    /// The (region, byte offset, bytes) a pointer word names; `None` for a range outside its region
    /// or field.
    pub fn range(&self, w: Word) -> Option<(u32, u64, u64)> {
        match w {
            Word::B { region, off, bytes } => {
                let (_, size) = self.regions.get(&region)?;
                (off.checked_add(bytes)? <= *size).then_some((region, off, bytes))
            }
            Word::M { field, off, bytes } => {
                let f = self.meta.get(&field)?;
                let r = meta_region(self)?;
                (off.checked_add(bytes)? <= f.bytes).then_some((r, f.offset + off, bytes))
            }
            _ => None,
        }
    }
}

/// A kernel call's arguments under manifest `m`; an error names the first word that does not fit
/// its parameter.
pub fn kernel_args(p: &Program, c: &Call, m: &Manifest) -> Result<Vec<Arg>, String> {
    if c.words.len() != m.params.len() {
        return Err(format!(
            "{}: {} words, manifest has {} parameters",
            c.entry,
            c.words.len(),
            m.params.len()
        ));
    }
    let mut out = Vec::new();
    for (j, (w, ty)) in c.words.iter().zip(&m.params).enumerate() {
        let a = match (ty.as_str(), *w) {
            ("ptr" | "null", Word::Null | Word::C(0)) => Arg::Null,
            ("ptr", Word::B { .. } | Word::M { .. }) => {
                p.range(*w)
                    .ok_or_else(|| format!("{}: word {j} {w:?} is outside its region", c.entry))?;
                Arg::Ptr(*w)
            }
            ("i64", Word::C(v)) => Arg::I64(v),
            ("i32", Word::C(v)) => Arg::I32(
                i32::try_from(v).map_err(|_| format!("{}: word {j} is not an i32", c.entry))?,
            ),
            ("f32", Word::C(v)) => Arg::F32(
                u32::try_from(v).map_err(|_| format!("{}: word {j} is not f32 bits", c.entry))?,
            ),
            _ => {
                return Err(format!(
                    "{}: word {j} {w:?} does not fit parameter type {ty}",
                    c.entry
                ))
            }
        };
        out.push(a);
    }
    Ok(out)
}

/// Check every call of `p` against the manifests: kernels' words against their parameters,
/// products' words (A, B, D, rows, workspace, workspace bytes), collectives' words. One line per
/// problem.
pub fn check(p: &Program, manifests: &BTreeMap<String, Manifest>) -> Vec<String> {
    let mut out = Vec::new();
    for (n, c) in p.calls.iter().enumerate() {
        let r = match c.kind {
            Kind::Kernel => match manifests.get(&c.entry) {
                None => Err(format!("no manifest for {}", c.entry)),
                Some(m) => kernel_args(p, c, m).map(|_| ()),
            },
            Kind::HipBlasLt => match (manifests.get(&c.entry), c.words.as_slice()) {
                (None, _) => Err(format!("no manifest for {}", c.entry)),
                (Some(_), [a, b, d, Word::C(_), ws, Word::C(_)]) => {
                    if [a, b, d, ws].iter().all(|w| p.range(**w).is_some()) {
                        Ok(())
                    } else {
                        Err(format!("{}: an operand is outside its region", c.entry))
                    }
                }
                _ => Err(format!(
                    "{}: product words are not A, B, D, rows, workspace, bytes",
                    c.entry
                )),
            },
            Kind::AllReduce => match c.words.as_slice() {
                [b, Word::C(n)] if p.range(*b).map(|x| x.2) == Some(2 * n.unsigned_abs()) => Ok(()),
                _ => Err(format!(
                    "{}: words are not one bf16 buffer and its count",
                    c.entry
                )),
            },
            Kind::AllGather => match c.words.as_slice() {
                [s, r, Word::C(n)]
                    if p.range(*s).map(|x| x.2) == Some(2 * n.unsigned_abs())
                        && p.range(*r).map(|x| x.2)
                            == Some(2 * n.unsigned_abs() * p.world as u64) =>
                {
                    Ok(())
                }
                _ => Err(format!(
                    "{}: words are not send, receive and count",
                    c.entry
                )),
            },
        };
        if let Err(e) = r {
            out.push(format!("call {n}: {e}"));
        }
    }
    out
}

/// The probe's metadata for a decode step of `p.rows` requests (one token each): token ids,
/// positions, KV slots, query starts, sequence lengths, pick rows and positions, greedy sampler
/// words (top-p 1.0, the rest 0), page table; the returned bytes are the whole metadata region.
/// Request `q` has `64 + (37q mod 180)` tokens and pages `1 + 16q ..`.
pub fn metadata(p: &Program) -> Result<Vec<u8>, String> {
    metadata_slot(p, 0)
}

/// [`metadata`] for record slot `slot` of the two-slot run: other tokens and lengths, and pages of
/// its own (slot `s` uses pages `1 + 16 (s rows + q) ..`), so the two records write disjoint KV
/// cells.
pub fn metadata_slot(p: &Program, rec: usize) -> Result<Vec<u8>, String> {
    metadata_step(p, rec, 0)
}

/// [`metadata_slot`] for refill `step` of slot `rec`: new tokens and lengths at every refill (the
/// slot's pages stay its own), so a stale buffer cannot pass for the next step's.
pub fn metadata_step(p: &Program, rec: usize, step: usize) -> Result<Vec<u8>, String> {
    let r = meta_region(p).ok_or("no metadata region")?;
    let size =
        usize::try_from(p.regions.get(&r).map_or(0, |x| x.1)).map_err(|_| "metadata size")?;
    let mut m = vec![0u8; size];
    let rows = p.rows;
    let width = 16usize;
    let lens: Vec<usize> = (0..rows)
        .map(|q| 64 + (q * 37 + rec * 13 + step * 29) % 180)
        .collect();
    let page = |q: usize, j: usize| 1 + (rec * rows + q) * width + j;
    let put = |m: &mut Vec<u8>, f: &Field, at: usize, bytes: &[u8]| -> Result<(), String> {
        let o = usize::try_from(f.offset).map_err(|_| "offset")? + at;
        if at + bytes.len() > usize::try_from(f.bytes).map_err(|_| "bytes")? {
            return Err(format!("{}: value past the field", f.kind));
        }
        m[o..o + bytes.len()].copy_from_slice(bytes);
        Ok(())
    };
    for f in p.meta.values() {
        for (q, &len) in lens.iter().enumerate() {
            let pos = len - 1;
            let slot = (page(q, pos / 16) * 16 + pos % 16) as i64;
            match f.kind.as_str() {
                "TokenIds" => put(
                    &mut m,
                    f,
                    4 * q,
                    &(((q * 7919 + p.rank * 31 + rec * 1009 + step * 131) % 128_256) as i32)
                        .to_le_bytes(),
                )?,
                "Positions" | "PickPositions" => {
                    put(&mut m, f, 8 * q, &(pos as i64).to_le_bytes())?
                }
                "SlotMapping" => put(&mut m, f, 8 * q, &slot.to_le_bytes())?,
                "SeqLens" => put(&mut m, f, 4 * q, &(len as i32).to_le_bytes())?,
                "PickRows" => put(&mut m, f, 4 * q, &(q as i32).to_le_bytes())?,
                "QueryStarts" => {
                    put(&mut m, f, 4 * q, &(q as i32).to_le_bytes())?;
                    put(&mut m, f, 4 * (q + 1), &((q + 1) as i32).to_le_bytes())?;
                }
                "SamplerWords" => put(&mut m, f, 28 * q + 8, &1.0f32.to_bits().to_le_bytes())?,
                "BlockTable" => {
                    let per_row =
                        usize::try_from(f.bytes / f.elem).map_err(|_| "table")? / rows.max(1);
                    let per_row = per_row.min(8192);
                    for j in 0..width {
                        put(
                            &mut m,
                            f,
                            4 * (q * per_row + j),
                            &(page(q, j) as i32).to_le_bytes(),
                        )?;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(m)
}

/// The metadata of step `step` of one continuing sequence (`run --slots --chain`): the same
/// requests at every step, each one position longer than at the step before, so each step reads the
/// KV row the step before it wrote (its parent, in flight on the other slot), and writes the next
/// one. Requests start at 16 to 63 tokens, each with 80 pages of 16 positions of its own, 1,280
/// positions; a step past them is an error.
pub fn metadata_chain(p: &Program, step: usize) -> Result<Vec<u8>, String> {
    let r = meta_region(p).ok_or("no metadata region")?;
    let size =
        usize::try_from(p.regions.get(&r).map_or(0, |x| x.1)).map_err(|_| "metadata size")?;
    let mut m = vec![0u8; size];
    let (rows, width) = (p.rows, 80usize);
    let page = |q: usize, j: usize| 1 + q * width + j;
    let put = |m: &mut Vec<u8>, f: &Field, at: usize, bytes: &[u8]| -> Result<(), String> {
        let o = usize::try_from(f.offset).map_err(|_| "offset")? + at;
        if at + bytes.len() > usize::try_from(f.bytes).map_err(|_| "bytes")? {
            return Err(format!("{}: value past the field", f.kind));
        }
        m[o..o + bytes.len()].copy_from_slice(bytes);
        Ok(())
    };
    for f in p.meta.values() {
        for q in 0..rows {
            let len = 16 + (q * 37) % 48 + step;
            if len > width * 16 {
                return Err(format!(
                    "step {step}: request {q} is past its {width} pages"
                ));
            }
            let pos = len - 1;
            let cell = (page(q, pos / 16) * 16 + pos % 16) as i64;
            match f.kind.as_str() {
                "TokenIds" => put(
                    &mut m,
                    f,
                    4 * q,
                    &(((q * 7919 + p.rank * 31 + step * 131) % 128_256) as i32).to_le_bytes(),
                )?,
                "Positions" | "PickPositions" => {
                    put(&mut m, f, 8 * q, &(pos as i64).to_le_bytes())?
                }
                "SlotMapping" => put(&mut m, f, 8 * q, &cell.to_le_bytes())?,
                "SeqLens" => put(&mut m, f, 4 * q, &(len as i32).to_le_bytes())?,
                "PickRows" => put(&mut m, f, 4 * q, &(q as i32).to_le_bytes())?,
                "QueryStarts" => {
                    put(&mut m, f, 4 * q, &(q as i32).to_le_bytes())?;
                    put(&mut m, f, 4 * (q + 1), &((q + 1) as i32).to_le_bytes())?;
                }
                "SamplerWords" => put(&mut m, f, 28 * q + 8, &1.0f32.to_bits().to_le_bytes())?,
                "BlockTable" => {
                    let per_row = (usize::try_from(f.bytes / f.elem).map_err(|_| "table")?
                        / rows.max(1))
                    .min(8192);
                    for j in 0..width {
                        put(
                            &mut m,
                            f,
                            4 * (q * per_row + j),
                            &(page(q, j) as i32).to_le_bytes(),
                        )?;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(m)
}

/// **The program of a second record slot**: the same calls, with every region of a kind in `moved`
/// (`Activation`, `Meta`) under the key `base + key`, so a second copy of those regions serves it;
/// the others (weights, the KV pool) are shared, as served.
pub fn slot_copy(p: &Program, base: u32, moved: &[&str]) -> Program {
    let mut q = p.clone();
    let movable: Vec<u32> = p
        .regions
        .iter()
        .filter(|(_, (k, _))| moved.contains(&k.as_str()))
        .map(|(i, _)| *i)
        .collect();
    q.regions = p
        .regions
        .iter()
        .map(|(i, v)| (if movable.contains(i) { i + base } else { *i }, v.clone()))
        .collect();
    for c in &mut q.calls {
        for w in &mut c.words {
            if let Word::B { region, .. } = w {
                if movable.contains(region) {
                    *region += base;
                }
            }
        }
    }
    q
}

/// The ranges a run of `p` with metadata `meta` is compared on: every activation region but the
/// products' workspace, the picks and the error word, and the KV cells the step writes.
pub fn outputs(p: &Program, meta: &[u8]) -> Vec<(u32, u64, u64)> {
    let mut outs = Vec::new();
    let ws: Vec<u32> = p
        .calls
        .iter()
        .filter(|c| c.kind == Kind::HipBlasLt)
        .filter_map(|c| c.words.get(4).and_then(|w| p.range(*w)).map(|x| x.0))
        .collect();
    for (&i, (kind, bytes)) in &p.regions {
        if kind == "Activation" && !ws.contains(&i) {
            outs.push((i, 0, *bytes));
        }
    }
    if let Some(m) = meta_region(p) {
        for f in p
            .meta
            .values()
            .filter(|f| f.kind == "Picks" || f.kind == "ErrorWord")
        {
            outs.push((m, f.offset, f.bytes));
        }
    }
    outs.extend(kv_ranges(p, meta));
    outs
}

/// The byte ranges of the KV pool the step's KV writes store (each row's slot, K and V, every
/// layer), from each `kv_write` call's words (key and value cache pointers, block and page strides)
/// and the probe's slots.
pub fn kv_ranges(p: &Program, meta: &[u8]) -> Vec<(u32, u64, u64)> {
    let mut out = Vec::new();
    let Some(slots) = p.meta.values().find(|f| f.kind == "SlotMapping") else {
        return out;
    };
    for c in p.calls.iter().filter(|c| c.entry.starts_with("kv_write")) {
        let (Some(kc), Some(vc), Some(Word::C(bs)), Some(Word::C(ps))) = (
            c.words.get(2),
            c.words.get(3),
            c.words.get(7),
            c.words.get(11),
        ) else {
            continue;
        };
        for q in 0..p.rows {
            let o = slots.offset as usize + 8 * q;
            let Some(b) = meta.get(o..o + 8) else {
                continue;
            };
            let mut le = [0u8; 8];
            le.copy_from_slice(b);
            let s = i64::from_le_bytes(le).unsigned_abs();
            let at = (s / 16) * bs.unsigned_abs() + (s % 16) * ps.unsigned_abs();
            for w in [kc, vc] {
                if let Some((r, off, _)) = p.range(*w) {
                    out.push((r, off + 2 * at, 1024));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "program m rank 0 world 2 class 0 rows 1 tokens 1 len 1 picks 1
region 0 Weights 4096
region 1 Activation 4096
region 2 Meta 256
region 3 State 1048576
meta 1 Positions 0 8 8
meta 2 SlotMapping{page:16,region:3} 8 8 8
upload 1
call embed_gather_bf16 1,1,1 b:1:0:16;b:0:0:4096;c:0;c:4096
call kv_write_bf16_kvh4_d128_p16 1,1,1 b:1:0:1024;b:1:0:1024;b:3:0:1048576;b:3:16384:1032192;m:2:0:8;c:512;c:3072;c:524288;c:128;c:0;c:0;c:512;c:0;c:0
call lt_l31_tp2_o_m1_8c4e3458 1,1,1 b:0:0:4096;b:1:0:16;b:1:16:16;c:1;b:1:0:64;c:64
call rccl_all_reduce_sum_h4096_bf16 1,1,1 b:1:0:16;c:8
";

    /// The program with the one manifest that it needs, whose `family` lines are `lines`.
    fn said(lines: &[&str]) -> Result<Program, String> {
        let family: Vec<Vec<String>> = lines
            .iter()
            .map(|l| l.split(' ').map(String::from).collect())
            .collect();
        parse(SAMPLE, &|_| {
            Ok(Manifest {
                family: family.clone(),
                ..Manifest::default()
            })
        })
    }

    fn sample() -> Program {
        said(&["coll all-reduce-sum 2 bf16"]).unwrap()
    }

    /// The manifest says which collective is called, whatever the name says. One of another group
    /// or type, or one that says it twice or not at all, is refused.
    #[test]
    fn a_collective_is_what_its_manifest_says() {
        assert_eq!(
            said(&["coll all-gather 2 bf16"]).unwrap().calls[3].kind,
            Kind::AllGather
        );
        let sum = "coll all-reduce-sum 2 bf16";
        let (four, words) = ("coll all-reduce-sum 4 bf16", "coll all-reduce-sum 2 i32");
        let wrong: [&[&str]; 5] = [
            &[],
            &[sum, sum],
            &[four],
            &[words],
            &["coll broadcast 0 2 bf16"],
        ];
        for lines in wrong {
            let why = said(lines).unwrap_err();
            assert!(
                why.contains("rccl_all_reduce_sum_h4096_bf16: its manifest says"),
                "{lines:?}: {why}"
            );
        }
    }

    #[test]
    fn a_program_parses_with_kinds_and_ranges() {
        let p = sample();
        assert_eq!((p.rank, p.world, p.rows), (0, 2, 1));
        assert_eq!(p.calls.len(), 4);
        assert_eq!(p.calls[2].kind, Kind::HipBlasLt);
        assert_eq!(p.calls[3].kind, Kind::AllReduce);
        assert_eq!(
            p.range(Word::M {
                field: 2,
                off: 0,
                bytes: 8
            }),
            Some((2, 8, 8))
        );
        assert_eq!(
            p.range(Word::B {
                region: 1,
                off: 4090,
                bytes: 16
            }),
            None
        );
    }

    #[test]
    fn kernel_words_are_resolved_by_parameter_type() {
        let p = sample();
        let m = Manifest {
            params: ["ptr", "ptr", "null", "f32"].map(String::from).to_vec(),
            ..Manifest::default()
        };
        let a = kernel_args(&p, &p.calls[0], &m).unwrap();
        assert_eq!(a[2], Arg::Null);
        assert_eq!(a[3], Arg::F32(4096));
        let bad = Manifest {
            params: ["ptr", "i64", "null", "f32"].map(String::from).to_vec(),
            ..Manifest::default()
        };
        assert!(kernel_args(&p, &p.calls[0], &bad)
            .unwrap_err()
            .contains("word 1"));
    }

    #[test]
    fn the_check_refuses_a_collective_whose_count_does_not_match_its_buffer() {
        let mut p = sample();
        assert!(check(&p, &BTreeMap::new())
            .iter()
            .all(|l| !l.contains("rccl")));
        p.calls[3].words[1] = Word::C(9);
        assert!(check(&p, &BTreeMap::new())
            .iter()
            .any(|l| l.contains("rccl_all_reduce")));
    }

    #[test]
    fn a_slot_copy_moves_activations_and_metadata_and_its_kv_cells_are_disjoint() {
        let p = sample();
        let q = slot_copy(&p, 100, &["Activation", "Meta"]);
        assert!(
            q.regions.contains_key(&101)
                && q.regions.contains_key(&102)
                && q.regions.contains_key(&0)
        );
        assert!(!q.regions.contains_key(&1));
        assert_eq!(
            q.calls[0].words[0],
            Word::B {
                region: 101,
                off: 0,
                bytes: 16
            }
        );
        assert_eq!(
            q.calls[0].words[1],
            Word::B {
                region: 0,
                off: 0,
                bytes: 4096
            }
        );
        assert_eq!(
            q.range(Word::M {
                field: 2,
                off: 0,
                bytes: 8
            }),
            Some((102, 8, 8))
        );
        let (m0, m1) = (metadata_slot(&p, 0).unwrap(), metadata_slot(&q, 1).unwrap());
        let (k0, k1) = (kv_ranges(&p, &m0), kv_ranges(&q, &m1));
        assert!(
            k0.iter()
                .all(|a| k1.iter().all(|b| a.1 + a.2 <= b.1 || b.1 + b.2 <= a.1)),
            "{k0:?} {k1:?}"
        );
    }

    /// From one step of the chain to the next, the sequence length and the position each grow by
    /// one, so a step reads what the step before it wrote.
    #[test]
    fn a_chain_step_writes_the_row_the_next_step_reads() {
        let mut p = sample();
        p.regions.insert(2, ("Meta".into(), 1 << 20));
        p.meta.insert(
            4,
            Field {
                kind: "SeqLens".into(),
                offset: 64,
                bytes: 4,
                elem: 4,
            },
        );
        let (a, b) = (
            metadata_chain(&p, 5).unwrap(),
            metadata_chain(&p, 6).unwrap(),
        );
        let len = |m: &[u8]| i32::from_le_bytes([m[64], m[65], m[66], m[67]]);
        assert_eq!(len(&b), len(&a) + 1);
        // Step 5 writes position len - 1; step 6 attends over len + 1 positions, that one included.
        let pos = |m: &[u8]| i64::from_le_bytes(m[0..8].try_into().unwrap());
        assert_eq!(pos(&b), pos(&a) + 1);
    }

    #[test]
    fn metadata_and_kv_ranges_follow_the_slots() {
        let p = sample();
        let m = metadata(&p).unwrap();
        // One request of 64 tokens: position 63 in its 4th page, page 1 + 3 = 4, slot 4 * 16 + 15.
        assert_eq!(&m[0..8], &63i64.to_le_bytes());
        assert_eq!(&m[8..16], &(4i64 * 16 + 15).to_le_bytes());
        let kv = kv_ranges(&p, &m);
        assert_eq!(
            kv,
            vec![
                (3, 2 * (4 * 524_288 + 15 * 512), 1024),
                (3, 16384 + 2 * (4 * 524_288 + 15 * 512), 1024)
            ]
        );
    }
}
