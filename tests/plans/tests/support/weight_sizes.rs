//! **How large a pinned checkpoint's weights are**: a committed table that holds, for each tensor
//! that a model's graph reads from its checkpoint, the least and the greatest element and the
//! largest 2-norm of a row. The bounds of the sizes in a run rest on it.
//!
//! [`stored`] reads the committed text, held to its digest and to the model's list of tensors.
//! [`scan_files`] makes the table anew from the checkpoint: it reads each file with the server's
//! own reader and holds it to its pinned SHA-256, one file in memory at a time.
#![allow(dead_code, reason = "each test target uses part of the support")]
use super::pinned::{bf16_numbers, digest, hex, pinned_file, weight_pins};
use coral_format_tensor::safetensors::Safetensors;
use coral_oracle::judge::stored::e4m3_val;
use coral_plan_schema::token_step::{elements, CheckpointTensor};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_tcb::digest::sha256;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// One tensor's line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sizes {
    pub least: f32,
    pub greatest: f32,
    /// The largest 2-norm of a row, not below the exact one. A tensor of one dimension is one row,
    /// and one of three has a row for each last dimension.
    pub row: f32,
}

impl Sizes {
    /// The largest element in absolute value.
    pub fn largest(self) -> f64 {
        f64::from(self.least)
            .abs()
            .max(f64::from(self.greatest).abs())
    }

    /// The largest `|1 + w|`: what a norm whose weight is stored as its distance from 1 multiplies
    /// by.
    pub fn scale(self) -> f64 {
        (1.0 + f64::from(self.least))
            .abs()
            .max((1.0 + f64::from(self.greatest)).abs())
    }
}

/// The table, by the tensor's name.
pub type Table = BTreeMap<String, Sizes>;

/// A committed table: its file's name and text, the text's SHA-256, and the text's first line.
pub struct Committed {
    pub file: &'static str,
    pub text: &'static str,
    pub sha256: &'static str,
    pub head: &'static str,
}

/// The table that `text` holds: a line for each tensor of `want`, in that order, and no other.
pub fn read(want: &[CheckpointTensor], text: &str) -> Result<Table, String> {
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let mut out = Table::new();
    for t in want {
        let line = lines.next().ok_or(format!("no line for {}", t.name))?;
        let of = line
            .strip_prefix(&format!("{}\t", t.name))
            .ok_or(format!("{line:?} is not {}", t.name))?;
        match of
            .split('\t')
            .map(str::parse)
            .collect::<Result<Vec<f32>, _>>()
            .as_deref()
        {
            Ok(&[least, greatest, row])
                if least <= greatest && [least, greatest, row].iter().all(|x| x.is_finite()) =>
            {
                out.insert(
                    t.name.clone(),
                    Sizes {
                        least,
                        greatest,
                        row,
                    },
                )
            }
            _ => {
                return Err(format!(
                    "{line:?}: not a least, a greatest and a row's number"
                ))
            }
        };
    }
    lines
        .next()
        .map_or(Ok(out), |l| Err(format!("{l:?}: one line too many")))
}

/// The committed table of the tensors `want`.
pub fn stored(want: &[CheckpointTensor], c: &Committed) -> Result<Table, String> {
    let digest = hex(&sha256(c.text.as_bytes()));
    if digest != c.sha256 {
        return Err(format!(
            "{} has SHA-256 {digest}, not the pinned {}",
            c.file, c.sha256
        ));
    }
    read(want, c.text)
}

/// The text that [`read`] reads back.
pub fn write(want: &[CheckpointTensor], head: &str, t: &Table) -> Result<String, String> {
    let mut out = format!("{head}\n");
    for w in want {
        let Sizes {
            least,
            greatest,
            row,
        } = t.get(&w.name).ok_or(format!("no file has {}", w.name))?;
        out += &format!("{}\t{least:e}\t{greatest:e}\t{row:e}\n", w.name);
    }
    Ok(out)
}

/// A tensor of the checkpoint that counts for a line of the table.
pub struct LineTensor {
    /// The line. Several tensors may have one, which then holds the largest of all.
    pub line: String,
    pub tensor: CheckpointTensor,
    /// Of a tensor of FP8 codes: its tensor of bf16 scales, one a block of so many rows and
    /// columns, by which each code is multiplied.
    pub scales: Option<(CheckpointTensor, [u64; 2])>,
}

/// The parts of a checkpoint that has each line as one bf16 tensor.
pub fn plain(want: &[CheckpointTensor]) -> Vec<LineTensor> {
    want.iter()
        .map(|t| LineTensor {
            line: t.name.clone(),
            tensor: t.clone(),
            scales: None,
        })
        .collect()
}

/// The sizes of a tensor whose rows have `width` elements: every element read once.
fn sizes(numbers: impl Iterator<Item = f32>, width: usize) -> Option<Sizes> {
    let (mut least, mut greatest, mut most, mut sum, mut at) =
        (f32::INFINITY, f32::NEG_INFINITY, 0.0f64, 0.0f64, 0);
    for x in numbers {
        if !x.is_finite() {
            return None;
        }
        (least, greatest) = (least.min(x), greatest.max(x));
        sum += f64::from(x) * f64::from(x);
        at += 1;
        if at == width {
            most = most.max(sum);
            (sum, at) = (0.0, 0);
        }
    }
    // The conversion rounds to the nearest, so the next number is above it.
    (at == 0).then(|| Sizes {
        least,
        greatest,
        row: (most.sqrt() as f32).next_up(),
    })
}

/// The sizes of each tensor of `parts` that `file` holds, by the tensor's name.
pub fn scan(
    file: &CheckpointFile<Safetensors>,
    parts: &[LineTensor],
) -> Result<Vec<(String, Sizes)>, String> {
    let at: BTreeMap<&[u8], usize> = (0..file.count())
        .map(|i| (&file.entry(i).name[..], i))
        .collect();
    // The bytes of the tensor `t`, if they are its elements in the format `dtype`, each of so many
    // bytes.
    let held = |t: &CheckpointTensor, dtype: &[u8], bytes: u64| {
        let i = *at.get(t.name.as_bytes())?;
        let data = file.tensor(i);
        (file.entry(i).dtype == dtype && data.len() as u64 == bytes * elements(&t.shape))
            .then_some(data)
    };
    let mut out = vec![];
    for LineTensor {
        tensor: t, scales, ..
    } in parts
        .iter()
        .filter(|p| at.contains_key(p.tensor.name.as_bytes()))
    {
        let width = t
            .shape
            .last()
            .copied()
            .and_then(|w| usize::try_from(w).ok())
            .ok_or("no width")?;
        let (of, what) = match scales {
            None => (
                held(t, b"BF16", 2).and_then(|b| sizes(bf16_numbers(b), width)),
                "bf16 numbers",
            ),
            Some((s, block)) => {
                let both = held(t, b"F8_E4M3", 1).zip(held(s, b"BF16", 2));
                (
                    both.and_then(|(codes, s)| scaled_sizes(codes, s, &t.shape, *block)),
                    "FP8 numbers with their scales",
                )
            }
        };
        out.push((
            t.name.clone(),
            of.ok_or(format!(
                "{}: not {} finite {what}",
                t.name,
                elements(&t.shape)
            ))?,
        ));
    }
    Ok(out)
}

/// The sizes of a matrix of FP8 codes, each times the scale of its block. The product of the two is
/// exact in an `f32`.
pub fn scaled_sizes(codes: &[u8], scales: &[u8], shape: &[u64], block: [u64; 2]) -> Option<Sizes> {
    let (&[rows, cols], values) = (
        shape,
        std::array::from_fn::<f32, 256, _>(|c| e4m3_val(c as u8)),
    ) else {
        return None;
    };
    let values = &values;
    let across = cols.div_ceil(block[1]) as usize;
    let scales: Vec<f32> = bf16_numbers(scales).collect();
    if scales.len() != rows.div_ceil(block[0]) as usize * across {
        return None;
    }
    let (cols, [down, wide]) = (cols as usize, block.map(|n| n as usize));
    let of_a_row = |(r, codes): (usize, _)| {
        let scales = &scales[r / down * across..][..across];
        <[u8]>::chunks(codes, wide)
            .zip(scales)
            .flat_map(|(codes, s)| codes.iter().map(move |c| values[*c as usize] * s))
    };
    sizes(
        codes.chunks_exact(cols).enumerate().flat_map(of_a_row),
        cols,
    )
}

/// The sizes of the checkpoint in the directory that the variable `var` names, whose files the
/// record `reference` pins: a line for each of `parts`' own, from their tensors.
pub fn scan_all(var: &str, reference: &str, parts: &[LineTensor]) -> Result<Table, String> {
    let dir = std::env::var(var).map_err(|_| format!("{var} is not set"))?;
    let files = weight_pins(reference)?;
    let lines: BTreeMap<&str, &str> = parts
        .iter()
        .map(|p| (&p.tensor.name[..], &p.line[..]))
        .collect();
    let (mut table, mut seen) = (Table::new(), BTreeSet::new());
    // One file after the other: its bytes are dropped when its tensors are read.
    for (name, pin) in &files {
        for (tensor, of) in scan(
            &pinned_file(&Path::new(&dir).join(name), digest(pin)?)?,
            parts,
        )? {
            let line = table.entry(lines[&tensor[..]].to_string()).or_insert(of);
            *line = Sizes {
                least: line.least.min(of.least),
                greatest: line.greatest.max(of.greatest),
                row: line.row.max(of.row),
            };
            if !seen.insert(tensor.clone()) {
                return Err(format!("{tensor} is in two files"));
            }
        }
    }
    println!(
        "== {} tensors in {} files, {} lines",
        seen.len(),
        files.len(),
        table.len()
    );
    if let Some(p) = parts.iter().find(|p| !seen.contains(&p.tensor.name)) {
        return Err(format!("no file has {}", p.tensor.name));
    }
    Ok(table)
}

/// **The scan**: [`scan_all`] gives the committed table `c`, a line for each of `want`, from the
/// tensors `parts`. It prints the table when it is another one.
pub fn scan_files(
    var: &str,
    reference: &str,
    (want, parts): (&[CheckpointTensor], &[LineTensor]),
    c: &Committed,
) -> Result<(), String> {
    check_committed(want, c, &scan_all(var, reference, parts)?)
}

/// `table` is the committed one `c`; else it is printed.
pub fn check_committed(
    want: &[CheckpointTensor],
    c: &Committed,
    table: &Table,
) -> Result<(), String> {
    if *table != stored(want, c)? {
        println!("== table\n{}== end", write(want, c.head, table)?);
        return Err("the committed table is not the one printed above".into());
    }
    Ok(())
}
