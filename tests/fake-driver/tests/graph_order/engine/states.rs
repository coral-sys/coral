//! **Whether the units of a step read and write the recurrent states that the step's tables name**,
//! worked out from the uploaded words alone and held against the units' own views: of each region
//! the state in the row that a request reads, if it has rows before, and those in the rows that it
//! writes: its last one, and one that it leaves on its way. Another request's state, and row 0,
//! which is nobody's, is no unit's to write. It needs no kernel.
use super::ranges::{both, bytes, joined, without, Span};
use super::unit::Unit;
use super::{to_usize, Engine, Setting};
use crate::drive::{kept_of, unit_tables};
use crate::say;
use crate::units::{of_tables, written, Moves, Step};

type R<T> = Result<T, String>;

/// One region of a store of states on one GPU, with the rows that the step's requests read and
/// write there.
struct Region {
    whole: Span,
    /// The bytes of a state.
    one: u64,
    reads: Vec<u64>,
    writes: Vec<u64>,
}

impl Region {
    fn rows(&self, rows: &[u64]) -> Vec<Span> {
        let of = |u: &u64| Span {
            gpu: self.whole.gpu,
            at: self.whole.at + u * self.one,
            bytes: self.one,
        };
        joined(rows.iter().map(of).collect())
    }
}

/// What each request does with the store of states, by the tables on every GPU, and the regions of
/// the store there. None for a model without.
fn regions(e: &Engine<'_, '_>, s: &Setting) -> R<(Vec<Moves>, Vec<Region>)> {
    let (mut moves, mut out) = (vec![], vec![]);
    let rows = |(r, c): (&std::ops::Range<i64>, &crate::drive::Client)| {
        let now = u32::try_from(r.end - r.start).map_err(|e| e.to_string())?;
        Ok((
            c.place
                .checked_sub(now)
                .ok_or("a request with fewer rows than the step has of it")?,
            now,
        ))
    };
    let rows = s
        .rows
        .iter()
        .zip(&s.clients)
        .map(rows)
        .collect::<R<Vec<_>>>()?;
    for (gpu, p) in s.places.iter().enumerate() {
        let kept = kept_of(p, e.f)?;
        if kept.recurrent_states.is_empty() {
            continue;
        }
        let (tables, places) =
            unit_tables(e.f, s.plan, &s.made[gpu], p)?.ok_or("a store of states without tables")?;
        moves = of_tables(
            &tables,
            &Step {
                places,
                rows: &rows,
                page: e.f.cells,
            },
        )?;
        let reads: Vec<u64> = moves.iter().filter_map(|m| m.reads).collect();
        let writes = written(&moves);
        out.extend(kept.recurrent_states.iter().map(|x| Region {
            whole: Span {
                gpu,
                at: x.at,
                bytes: x.units * x.bytes,
            },
            one: x.bytes,
            reads: reads.clone(),
            writes: writes.clone(),
        }));
    }
    Ok((moves, out))
}

impl Engine<'_, '_> {
    /// By request the unit of the store that gets its last state, by the step's own tables. Empty
    /// for a model without.
    pub fn units_left(&self, s: &Setting) -> R<Vec<u64>> {
        Ok(regions(self, s)?.0.iter().map(|m| m.leaves).collect())
    }
}

/// What the units do in `region`, against its rows: the first thing that is not as the tables say.
fn matches_tables(units: &[Unit], region: &Region) -> R<(u64, u64)> {
    let here = std::slice::from_ref(&region.whole);
    let of = |spans: Vec<Span>| both(&joined(spans), here);
    let (reads, writes) = (region.rows(&region.reads), region.rows(&region.writes));
    let (mut read, mut written) = (vec![], vec![]);
    for u in units {
        let ins = of((0..u.contract().inputs.len())
            .flat_map(|p| u.input(p))
            .copied()
            .collect());
        let mut outs = vec![];
        for o in 0..u.contract().outputs.len() {
            let out = of(u.output(o).to_vec());
            if !both(&out, &outs).is_empty() {
                return Err(format!(
                    "unit {} writes a state by output {o} that another output of it has",
                    u.unit
                ));
            }
            outs = joined([outs, out].concat());
        }
        let more = without(&of(u.classes.may_write.clone()), &writes);
        if !more.is_empty() {
            return Err(format!(
                "unit {} may write {more:?} of a state that no request of the step writes",
                u.unit
            ));
        }
        if !both(&outs, &written).is_empty() {
            return Err(format!(
                "unit {} writes a state that a unit before it left",
                u.unit
            ));
        }
        // A unit that changes a state in place reads the old one first: what it reads is the row
        // before the step, unless a unit of the step has written it.
        read.extend(without(&ins, &written));
        written = joined([written, outs].concat());
    }
    let read = joined(read);
    if written != writes {
        return Err(format!(
            "the units leave {written:?}, the tables name {writes:?}"
        ));
    }
    if read != reads {
        return Err(format!(
            "the units read {read:?}, the tables name {reads:?}"
        ));
    }
    Ok((bytes(&read), bytes(&written)))
}

/// **Every region of the store of states at `s`**: exactly one unit leaves each state that a
/// request writes, whole, and the states that are read are those of the requests with rows before,
/// whole. Then the same with another row in what is expected, in the place of the first that is
/// read and of each that is written: all have to be refused, else the check sees nothing. And with
/// an old state that stays among those that are written.
///
/// # Errors
/// The first region that is not so, or a wrong row that was not seen.
pub fn held(e: &Engine<'_, '_>, s: &Setting, units: &[Unit]) -> R<()> {
    let (moves, regions) = regions(e, s)?;
    let (mut read, mut written, mut seen) = (0, 0, 0);
    for region in &regions {
        let (r, w) = matches_tables(units, region)
            .map_err(|why| format!("states at {:#x}: {why}", region.whole.at))?;
        read += r;
        written += w;
        let units_of = region.whole.bytes / region.one;
        let free = (1..units_of).find(|u| !region.reads.contains(u) && !region.writes.contains(u));
        let free = free.ok_or("no row of the store is free for the control")?;
        let other = |rows: &[u64]| [&[free], rows.get(1..).unwrap_or(&[])].concat();
        let wrong = |reads: Vec<u64>, writes: Vec<u64>| Region {
            whole: region.whole,
            one: region.one,
            reads,
            writes,
        };
        let in_place_of = |u: &u64| {
            region
                .writes
                .iter()
                .map(|w| if w == u { free } else { *w })
                .collect()
        };
        let mut planted: Vec<Region> = region
            .writes
            .iter()
            .map(|u| wrong(region.reads.clone(), in_place_of(u)))
            .collect();
        let stays = region.reads.iter().find(|u| !region.writes.contains(u));
        planted.extend(
            stays.map(|u| wrong(region.reads.clone(), [&region.writes[..], &[*u]].concat())),
        );
        if !region.reads.is_empty() {
            planted.push(wrong(other(&region.reads), region.writes.clone()));
        }
        for wrong in planted {
            if matches_tables(units, &wrong).is_ok() {
                return Err(format!(
                    "states at {:#x}: another request's row was not seen",
                    region.whole.at
                ));
            }
            seen += 1;
        }
    }
    if !regions.is_empty() {
        let rows = to_usize(regions[0].whole.bytes / regions[0].one);
        say(&format!(
            "STATES: {} regions of {rows} rows, {} requests of which {} have rows before, {} go into another row and {} leave one more on the way; {read} bytes read and {written} left, as the tables name them; {seen} of {seen} wrong rows seen",
            regions.len(),
            s.rows.len(),
            regions[0].reads.len(),
            moves.iter().filter(|m| m.reads.is_some() && !m.in_place()).count(),
            moves.iter().filter(|m| m.keeps.is_some()).count()
        ));
    }
    Ok(())
}
