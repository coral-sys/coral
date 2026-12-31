//! **The notes by processor of a unit on the open server** ([`super::notes`]): which of its
//! launches notes, the two buffers, and what its maps may hold.
use super::memory_on::On as Asked;
use super::notes::Notes;
use super::ranges::Span;
use super::{on, R};
use crate::home::MAP;
use crate::probe::{is_note, mapped, shared, NOTED};
use std::collections::BTreeSet;

/// **The buffers in which a launch of the unit notes**; none for a unit without such a launch.
///
/// # Errors
/// A launch that notes without the two buffers, whose pointers are other ones than are known, or
/// whose runs' starts are no table of the step.
pub fn of_unit(asked: &mut Asked<'_, '_, '_>) -> R<Vec<Notes>> {
    let (s, unit) = (asked.s, asked.u.unit);
    let calls = asked.e.calls(s, asked.u, &[])?;
    let (buffers, tables) = (asked.e.buffers(s), asked.e.members(s));
    let mut out = vec![];
    for (gpu, calls) in calls.iter().enumerate() {
        let noting = on(&asked.e.f.gpus[gpu], |b| {
            Ok(calls
                .iter()
                .filter(|(_, c)| is_note(b.probe_dev(), c))
                .map(|x| x.1.clone())
                .collect::<Vec<_>>())
        })?;
        if noting.is_empty() {
            continue;
        }
        let fail =
            |what: &str| format!("unit {unit}, GPU {gpu}: a launch notes tensor maps, and {what}");
        let place = |name: &str| {
            buffers
                .iter()
                .find(|b| b.0 == shared(name) && b.1.gpu == gpu)
                .map(|b| b.1)
        };
        let [Some(maps), Some(loads)] = NOTED.map(|n| place(n.0)) else {
            return Err(fail("the plan has no buffers of their names"));
        };
        let (mut keys, mut values, mut outputs) =
            (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        let mut starts = BTreeSet::new();
        for call in &noting {
            let of = mapped(call, [maps.at, loads.at])?
                .ok_or_else(|| fail("it is not given the first of the buffers"))?;
            keys.insert(of.keys);
            values.insert(of.values);
            outputs.insert(of.outputs);
            starts.insert(
                of.starts
                    .ok_or_else(|| fail("no pointer to its runs' starts"))?,
            );
        }
        let Some(first) = starts.pop_first().filter(|_| starts.is_empty()) else {
            return Err(fail("its launches have other runs"));
        };
        // One start for each request, and where the last one ends.
        let table = Span {
            gpu,
            at: first,
            bytes: 4 * (s.rows.len() as u64 + 1),
        };
        if !tables
            .iter()
            .any(|t| t.1.gpu == gpu && t.1.at <= table.at && table.end() <= t.1.end())
        {
            return Err(fail("the starts of its runs are no table of the step"));
        }
        let stand = asked
            .e
            .get(&[table])?
            .into_iter()
            .flat_map(|b| b.bytes)
            .collect::<Vec<u8>>();
        let starts: Vec<u32> = stand
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        // A request that the rule leaves out has a run without a row: in a step beside draft tokens
        // those stand first, and the first run begins behind them.
        let rising = starts.windows(2).all(|w| w[0] <= w[1]);
        let runs: Vec<&[u32]> = starts.windows(2).filter(|w| w[0] < w[1]).collect();
        let whole = starts.last().map(|n| i64::from(*n)) == s.rows.last().map(|r| r.end);
        if !rising || !whole || starts.len() != s.rows.len() + 1 {
            return Err(fail(&format!(
                "its runs' ends are not as they are known: {starts:?}"
            )));
        }
        if maps.bytes < MAP as u64 || maps.bytes * 2 != loads.bytes {
            return Err(fail("the buffers' sizes are not as they are known"));
        }
        let from = runs
            .first()
            .map(|w| w[0])
            .ok_or_else(|| fail("no request of the step has a run"))?;
        let ends: Vec<u32> = runs.iter().map(|w| w[1]).collect();
        let of = |x: BTreeSet<u64>| x.into_iter().collect::<Vec<u64>>();
        let (maps_of, loads_of) = (vec![of(outputs)], vec![of(keys), of(values)]);
        for ((name, _), at, own) in [(NOTED[0], maps, maps_of), (NOTED[1], loads, loads_of)] {
            out.push(Notes {
                name: format!("{name} of GPU {gpu}"),
                at,
                own,
                from,
                ends: ends.clone(),
            });
        }
    }
    Ok(out)
}
