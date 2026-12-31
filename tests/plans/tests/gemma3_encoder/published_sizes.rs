//! **The picture part at its published sizes** against rows that the authors' code computed in 32
//! bits: 4,096 patches, 27 layers, 439 tensors.
//!
//! The run is ignored, since the checks on main hold no checkpoint. By name:
//! `CORAL_GEMMA3_CHECKPOINT=<directory> CORAL_GEMMA3_PICTURE_REF=<directory> cargo test --release
//! -p coral-test-plans --test gemma3_encoder
//! published_sizes::the_checkpoints_rows_are_the_published_ones -- --ignored --nocapture`. The
//! first directory has the safetensors files, and `config.json` unless it is the 27B; the second
//! `pixels.f32`, the picture as numbers from -1 to 1, and `projected.f32`, the rows. It holds about
//! 7 GB. The files' digests are the caller's to check.
use coral_model_gemma3::vision::{tensors, Vision, VisionConfig, PIXEL};
use coral_plan_schema::token_step::{elements, CheckpointTensor};
use coral_test_plans::config;
use coral_test_plans::picture::{no_other, walk};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const LARGE: &str = include_str!("../../../../std/models/configs/gemma3_27b.config.json");
/// How far a number may be from the authors' one, as a share of the largest of all rows.
const NEAR: f64 = 1e-3;

fn folder(key: &str) -> Result<PathBuf, String> {
    std::env::var(key)
        .map(PathBuf::from)
        .map_err(|_| format!("{key} names no directory"))
}

fn floats(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// The bf16 tensors `want` of the safetensors files in `dir`, each with the shape that the model
/// gives it.
fn read(dir: &Path, want: &[CheckpointTensor]) -> Result<BTreeMap<String, Vec<f64>>, String> {
    let said = |e: std::io::Error| e.to_string();
    let mut found = BTreeMap::new();
    for entry in std::fs::read_dir(dir).map_err(said)? {
        let path = entry.map_err(said)?.path();
        if path.extension().is_none_or(|e| e != "safetensors") {
            continue;
        }
        let mut file = File::open(&path).map_err(said)?;
        let mut length = [0; 8];
        file.read_exact(&mut length).map_err(said)?;
        let length = u64::from_le_bytes(length);
        let mut header = vec![0; length as usize];
        file.read_exact(&mut header).map_err(said)?;
        let header: serde_json::Value =
            serde_json::from_slice(&header).map_err(|e| e.to_string())?;
        for t in want {
            let Some(row) = header.get(&t.name) else {
                continue;
            };
            let shape: Vec<u64> =
                serde_json::from_value(row["shape"].clone()).map_err(|e| e.to_string())?;
            if row["dtype"] != "BF16" || shape != t.shape {
                return Err(format!("{} is stored as {row}", t.name));
            }
            let at = row["data_offsets"][0].as_u64().ok_or("no offset")?;
            file.seek(SeekFrom::Start(8 + length + at)).map_err(said)?;
            let mut bytes = vec![0; 2 * elements(&t.shape) as usize];
            file.read_exact(&mut bytes).map_err(said)?;
            // The upper half of the 32-bit float of the same value.
            let number = |b: &[u8]| {
                f64::from(f32::from_bits(
                    u32::from(u16::from_le_bytes([b[0], b[1]])) << 16,
                ))
            };
            if found
                .insert(t.name.clone(), bytes.chunks_exact(2).map(number).collect())
                .is_some()
            {
                return Err(format!("{} is in two files", t.name));
            }
        }
    }
    Ok(found)
}

#[test]
#[ignore = "reads a checkpoint, which the checks on main do not hold"]
fn the_checkpoints_rows_are_the_published_ones() -> Result<(), String> {
    let (checkpoint, reference) = (
        folder("CORAL_GEMMA3_CHECKPOINT")?,
        folder("CORAL_GEMMA3_PICTURE_REF")?,
    );
    let text = std::fs::read_to_string(checkpoint.join("config.json")).unwrap_or(LARGE.into());
    let c = VisionConfig::read(&mut config(&text)?).map_err(|e| format!("{e:?}"))?;
    let (graph, vision) = Vision::alone(c)?;
    let want = tensors(&vision.config);
    let mut stored = read(&checkpoint, &want)?;
    assert_eq!((want.len(), stored.len()), (439, 439), "tensors");
    let mut leaves = BTreeMap::new();
    for (t, n) in want.iter().zip(&vision.weights) {
        leaves.insert(
            n.0,
            Arc::new(
                stored
                    .remove(&t.name)
                    .ok_or(format!("no tensor {}", t.name))?,
            ),
        );
    }
    // The bytes that the saved numbers were made from: `(a x - b) / d` turned round, and each a
    // whole number.
    let [a, b, d] = PIXEL.map(|n| n as f64);
    let pixels = floats(&reference.join("pixels.f32"))?;
    let bytes: Vec<f64> = pixels.iter().map(|p| (f64::from(*p) * d + b) / a).collect();
    let off = bytes
        .iter()
        .map(|x| (x - x.round()).abs())
        .fold(0.0, f64::max);
    assert!(
        off < 1e-3 && bytes.iter().all(|x| (0.0..=255.0).contains(&x.round())),
        "no bytes: {off}"
    );
    leaves.insert(
        vision.picture.0,
        Arc::new(bytes.iter().map(|x| x.round()).collect()),
    );

    let start = std::time::Instant::now();
    let rows = walk(&graph, &leaves, vision.rows, &no_other);
    let seconds = start.elapsed().as_secs_f64();
    let published = floats(&reference.join("projected.f32"))?;
    assert_eq!(rows.len(), published.len());
    let largest = published
        .iter()
        .fold(0.0, |m: f64, x| m.max(f64::from(*x).abs()));
    let away: Vec<f64> = rows
        .iter()
        .zip(&published)
        .map(|(x, y)| (x - f64::from(*y)).abs())
        .collect();
    let (far, mean) = (
        away.iter().copied().fold(0.0, f64::max),
        away.iter().sum::<f64>() / away.len() as f64,
    );
    println!(
        "{} rows of {}: the farthest number is {far:.3e} away, the mean {mean:.3e}, the largest number {largest:.3}; {seconds:.0} s",
        vision.config.places(),
        vision.config.text_hidden
    );
    assert!(far / largest < NEAR, "{far} of {largest}");
    // Seen to be no empty comparison: the rows of the next place are far away.
    let width = vision.config.text_hidden as usize;
    let shifted = rows
        .iter()
        .zip(&published[width..])
        .map(|(x, y)| (x - f64::from(*y)).abs())
        .fold(0.0, f64::max);
    assert!(
        shifted / largest > 100.0 * NEAR,
        "rows shifted by one are as near: {shifted}"
    );
    Ok(())
}
