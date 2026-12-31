//! **[`super::laid`] on the open server**: which tables of a unit may hold other words, and the
//! laying of them.
use super::laid::{self, ends, Table, Way};
use super::ranges::Span;
use super::unit::{At, Unit};
use super::{Bytes, Engine, Setting, R};
use crate::gpu;
use coral_plan_analysis::args::DeviceAddr;
use coral_oracle::questions::{MADE_FOR_LAUNCHES, MAY_BE_OTHERS};

/// The most words that a table may have for each of them to be asked by itself: a word a request,
/// or a few.
const MOST_WORDS: usize = 4096;

fn bytes(words: &[i32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// What is known of the tables that another unit made for the launches of a unit.
#[derive(Default)]
pub struct Found {
    /// Those with a word that may be another one.
    pub free: Vec<Table>,
    /// Those that the facts fix whole.
    pub fixed: Vec<Table>,
    /// What the log says of each: what stands there, and whether the facts allow others.
    pub said: Vec<String>,
    /// Those that cannot be laid, and why.
    pub gaps: Vec<String>,
}

/// **The tables of `u` that another unit made for its launches alone**, with the ends of what the
/// entry facts allow of each word. Nothing on the GPU changes. None where no kernel runs: nobody
/// made the words there.
///
/// # Errors
/// The GPU's.
pub fn found(e: &mut Engine<'_, '_>, s: &Setting, u: &Unit) -> R<Found> {
    let mut out = Found::default();
    if !gpu::KERNELS_RUN {
        return Ok(out);
    }
    let names = e.buffers(s);
    let mut mem = e.words_now(s, &u.made)?;
    for at in &u.for_launches {
        let name = names
            .iter()
            .find(|x| x.1 == *at)
            .map_or("?", |x| x.0.as_str());
        let mut gap = |why: &str| {
            out.gaps.push(format!(
                "{MADE_FOR_LAUNCHES}{name}, are not laid by hand: {why}"
            ))
        };
        let was = e.get(&[*at])?;
        let now: Vec<i32> = was
            .iter()
            .flat_map(|x| x.bytes.as_chunks::<4>().0)
            .map(|w| i32::from_le_bytes(*w))
            .collect();
        if now.is_empty() || now.len() > MOST_WORDS || !u.narrow {
            gap(&format!(
                "{} bytes, or words that are not of 4 bytes",
                at.bytes
            ));
            continue;
        }
        if let Some(why) = u.tied(&e.at(s), *at) {
            gap(why);
            continue;
        }
        let place = DeviceAddr {
            device: e.first_row + at.gpu as u64,
            offset: at.at,
        };
        let table = {
            let here = e.at(s);
            let mut takes = |words: &[i32]| {
                mem.replace(place, bytes(words));
                Ok(u.ask(&At { mem: &mem, ..here }).is_ok())
            };
            let table = ends(*at, &now, &mut takes);
            takes(&now)?;
            table?
        };
        if table.is_unbounded() {
            gap("its entry facts leave a word without a bound");
            continue;
        }
        let of = |x: &[i32]| {
            (
                x.iter().min().copied().unwrap_or(0),
                x.iter().max().copied().unwrap_or(0),
            )
        };
        let ((a, b), (least, most)) = (of(&now), (of(&table.least).0, of(&table.most).1));
        let may = if table.is_free() {
            MAY_BE_OTHERS
        } else {
            "no other is allowed"
        };
        out.said.push(format!(
            "{MADE_FOR_LAUNCHES}{name}: {a} to {b}, by the entry facts {least} to {most}: {may}"
        ));
        if table.is_free() {
            &mut out.free
        } else {
            &mut out.fixed
        }
        .push(table);
    }
    Ok(out)
}

/// **Lays `tables` by `way`**, and asks the entry facts of all of them together. The fact that does
/// not hold, if one does not: then nothing is laid, and nothing may be launched so.
///
/// # Errors
/// The GPU's.
pub fn lay(
    e: &mut Engine<'_, '_>,
    s: &Setting,
    u: &Unit,
    tables: &[Table],
    way: Way,
) -> R<Option<String>> {
    let laid: Vec<(Span, Vec<i32>)> = laid::words(tables, way);
    let mut mem = e.words_now(s, &u.made)?;
    for (at, words) in &laid {
        mem.replace(
            DeviceAddr {
                device: e.first_row + at.gpu as u64,
                offset: at.at,
            },
            bytes(words),
        );
    }
    if let Err(why) = u.ask(&At {
        mem: &mem,
        ..e.at(s)
    }) {
        return Ok(Some(why));
    }
    e.put(
        &laid
            .iter()
            .map(|(at, words)| Bytes {
                at: *at,
                bytes: bytes(words),
            })
            .collect::<Vec<_>>(),
    )?;
    Ok(None)
}
