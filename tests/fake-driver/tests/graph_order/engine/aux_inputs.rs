//! **Auxiliary inputs of a request**: which kinds the served rule names, a prompt with values in
//! it, the records that make something of them, and the step whose rows read that. What a value is,
//! how long it is and which tokens stand for its rows is all read from the rule and the plans. A
//! target whose rule names none has no such record, and nothing here is asked of it.
use super::{said, Engine, Setting};
use crate::drive::{
    admit_with, leave_all, placed_at, value_step, Client, Fixed, Half, Makes, Running, GREEDY,
};
use crate::guard::{is_plan_with, Asked};
use crate::model::{Library, Rule};
use crate::qualify::value_rows::ValueRows;
use crate::say;
use crate::shared::Handle;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::AssertData;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::Library as Parts;
use coral_server_worker::wire::NamedTensorWire;
use coral_runtime_serving::{TensorCodec, WordKindData};
use coral_runtime_requests::tensor::{IntKind, TensorCodecWire, TensorDataWire};
use std::sync::atomic::{AtomicUsize, Ordering};

type R<T> = Result<T, String>;

/// How many values this run has made: the number that the next one is drawn by.
static DRAWN: AtomicUsize = AtomicUsize::new(0);

/// A kind of auxiliary input that a request may have.
#[derive(Clone, Debug)]
pub struct Kind {
    /// Its place in the rule's links.
    at: usize,
    /// The plan that makes something of such a value.
    pub plan: usize,
    /// How many of them the store holds, and which parameter of that plan says the place of its
    /// own.
    pub units: u32,
    unit: Option<usize>,
    /// Whether the plan is captured.
    captured: bool,
    /// The name of its tensors in a request, their format and their shape.
    name: String,
    form: IntKind,
    shape: Vec<u64>,
    /// The word that stands for its first row, and how many rows it has.
    first: u32,
    pub rows: usize,
}

/// **The kinds that the served rule names**, each with the plan that takes its leaf in.
///
/// # Errors
/// A kind that this program cannot write a request for: one that no plan takes in, one for the
/// whole request, or one in a number format that is no integer's.
pub fn kinds(f: &Fixed<'_>) -> R<Vec<Kind>> {
    let Some(rule) = f.d.policy.decode.first() else {
        return Ok(vec![]);
    };
    let links = <Rule as DecodeSpec<<Library as Parts>::Ops>>::links_exec(&rule.attributes);
    let of = |(at, b): (usize, &coral_plan_ir::plugin::links::AuxInputKindData)| {
        let takes = |a: &AssertData| matches!(a, AssertData::Stores { target, .. } if target.node.base == b.leaf);
        let makes = |q: &usize| {
            matches!(f.plans.plans[*q].role, PlanRole::Value(_))
                && f.d.plans[*q].entry.iter().any(takes)
        };
        let plan = (0..f.plans.plans.len())
            .find(makes)
            .ok_or(format!("no plan takes in a value of `{}`", b.name))?;
        // Of the numbers that a record of the plan sets one has several values: the place that it
        // leaves its value in.
        let unit = f.d.plans[plan].frame.params.iter().position(|r| r.0 < r.1);
        let units = unit.map_or(1, |p| f.d.plans[plan].frame.params[p].1 + 1);
        let places = b
            .places
            .as_ref()
            .ok_or(format!("a value of `{}` has no rows of the prompt", b.name))?;
        let form = match b.codec {
            TensorCodec::Int(WordKindData::U8) => IntKind::U8,
            TensorCodec::Int(WordKindData::U32) => IntKind::U32,
            TensorCodec::Int(WordKindData::I32) => IntKind::I32,
            _ => {
                return Err(format!(
                    "a value of `{}` is in a format that nobody makes here",
                    b.name
                ))
            }
        };
        Ok(Kind {
            at,
            plan,
            units: u32::try_from(units).map_err(said("the places of a store"))?,
            unit,
            captured: f.plans.deployment.plans[plan].captured.is_some(),
            name: b.name.clone(),
            form,
            shape: b.shape.clone(),
            first: u32::try_from(places.first).map_err(said("a word"))?,
            rows: usize::try_from(places.rows).map_err(said("a value's rows"))?,
        })
    };
    links.aux_input_kinds.iter().enumerate().map(of).collect()
}

impl Kind {
    /// Its plan, as the session is asked for a record of it.
    fn makes(&self) -> Makes {
        (self.plan, self.at, self.units, self.captured)
    }

    /// What the steps of its plans go by.
    #[must_use]
    pub fn value_rows(&self) -> ValueRows {
        ValueRows(self.rows)
    }

    /// The rows that `n` values take in a prompt: each has a token of the text before it, and one
    /// stands after the last.
    #[must_use]
    pub fn room(&self, n: usize) -> usize {
        self.value_rows().room(n)
    }

    /// How many values fit into `rows` rows.
    #[must_use]
    pub fn fit(&self, rows: usize) -> usize {
        self.value_rows().fit(rows)
    }

    /// Whether a request that takes in `rows` rows has an auxiliary input in them: it has room for
    /// one, or its rows are one and nothing else, and its prompt goes on behind them.
    #[must_use]
    pub fn holds(&self, rows: usize) -> bool {
        self.value_rows().holds(rows)
    }

    /// **`tokens` with as many values as fit after its first `before` rows**, and the values, each
    /// with other bytes than every other one of this run: so none is found in its store already,
    /// each has a record of its own, and the places of the store come in turn. Where the rows after
    /// `before` are one value and nothing else, the prompt gets one token more behind it: a value
    /// never ends a prompt.
    ///
    /// # Errors
    /// A shape of more bytes than this host counts.
    pub fn laid(&self, mut tokens: Vec<u32>, before: usize) -> R<(Vec<u32>, Vec<NamedTensorWire>)> {
        let alone = self.value_rows().laid(tokens.len(), before) > tokens.len();
        if alone {
            tokens.push(tokens[before - 1]);
        }
        let n = if alone {
            1
        } else {
            self.fit(tokens.len() - before)
        };
        let first = if alone { before } else { before + 1 };
        let mut beside = vec![];
        for i in 0..n {
            let from = first + i * (self.rows + 1);
            tokens[from..from + self.rows]
                .iter_mut()
                .zip(self.first..)
                .for_each(|(t, word)| *t = word);
            beside.push(NamedTensorWire {
                name: self.name.clone(),
                data: self.value(DRAWN.fetch_add(1, Ordering::Relaxed))?,
            });
        }
        Ok((tokens, beside))
    }

    /// The value of number `seed`: every byte drawn, so a row that is read elsewhere is another
    /// one. A word of 32 bits has the last byte 0, and is so a small number.
    fn value(&self, seed: usize) -> R<TensorDataWire> {
        let width = if self.form == IntKind::U8 { 1 } else { 4 };
        let count = self
            .shape
            .iter()
            .try_fold(1u64, |n, x| n.checked_mul(*x))
            .ok_or("a value too large")?;
        let count = usize::try_from(count).map_err(said("a value"))?;
        let drawn = |i: usize| {
            let x = ((seed as u64) << 32 | i as u64)
                .wrapping_add(1)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let x = (x ^ x >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            (x ^ x >> 27).to_le_bytes()
        };
        let byte = |i: usize| {
            if width == 4 && i % 4 == 3 {
                0
            } else {
                drawn(i / 8)[i % 8]
            }
        };
        let codec = TensorCodecWire::Int(self.form);
        Ok(TensorDataWire {
            codec,
            shape: self.shape.clone(),
            bytes: (0..count * width).map(byte).collect(),
        })
    }
}

/// A record for each value of kind `k` that `clients` bring, that their next step reads and that
/// has no place in its store: how many there were.
///
/// # Errors
/// The session's, and a store with too few places for one step.
pub(crate) fn values_made(
    s: &mut Running,
    gpus: &[Handle],
    k: &Kind,
    clients: &[Client],
) -> R<u32> {
    let next: Vec<_> = clients
        .iter()
        .filter(|c| c.has_aux_inputs)
        .map(|c| (c.name, c.place, c.long()))
        .collect();
    let mut made = 0;
    while value_step(s, gpus, k.makes(), &next)?.is_some() {
        made += 1;
        if made > k.units {
            return Err(format!(
                "{made} records for one step, and the store has {} places",
                k.units
            ));
        }
    }
    Ok(made)
}

impl Engine<'_, '_> {
    /// **What the rows of `clients`' next step read of their values lies in its store after this**:
    /// a record for each value that has no place there.
    ///
    /// # Errors
    /// The session's, and a store with too few places for one step.
    pub(super) fn values_computed(&mut self, clients: &[Client]) -> R<()> {
        self.restore()?;
        for k in kinds(self.f)? {
            let made = values_made(self.s, self.f.gpus, &k, clients)?;
            say(&format!(
                "BROUGHT: {made} values of kind {} were made for the step",
                k.at
            ));
        }
        Ok(())
    }

    /// Whether `calls` are those of a record of the plan of `k` that leaves its value on place
    /// `unit`, on every GPU: what the guard says of each.
    fn is_record_of(
        &self,
        k: &Kind,
        places: &[crate::drive::Places],
        calls: &[Vec<Asked>],
        unit: i64,
    ) -> R<Vec<String>> {
        let mut params = self.f.plans.deployment.plans[k.plan].frame.params.clone();
        if let Some(p) = k.unit {
            params[p] = (unit, unit);
        }
        let of = |(g, (calls, p)): (usize, (&Vec<Asked>, &crate::drive::Places))| {
            let at = |b: u64| p.by_number.get(usize::try_from(b).ok()?).copied().flatten();
            is_plan_with(
                self.f.plans,
                k.plan,
                self.first_row + g as u64,
                calls,
                &params,
                at,
            )
        };
        calls.iter().zip(places).enumerate().map(of).collect()
    }

    /// **The next `next` values that the session makes a place for end on the last place of the
    /// store of `k`**: a request of its own has auxiliary inputs before them, a record for each,
    /// until the place that comes behind its last one is the right one. The session gives the
    /// lowest free place, and where none is free the one whose value was made first. No value of
    /// this run is another one's ([`Kind::laid`]), so its places come in turn, and one round of
    /// them is enough. The request ends here, for a full step wants every request slot; its values
    /// stay where they lie, as those of any request that ended.
    ///
    /// # Errors
    /// The session's; more values than the store has places; and places that do not come in turn.
    pub fn last_place_next(&mut self, k: &Kind, next: u32) -> R<()> {
        /// Its prompt is no other request's.
        const OWN: usize = 7_001;
        if next == 0 || k.unit.is_none() {
            return Ok(());
        }
        // The place before the first of theirs; before place 0 stands the last.
        let before = k
            .units
            .checked_sub(next)
            .ok_or(format!("{next} values of a step, and {} places", k.units))?;
        let before = i64::from(before.checked_sub(1).unwrap_or(k.units - 1));
        self.restore()?;
        let long = u32::try_from(k.room(k.units as usize)).map_err(said("a prompt"))?;
        let (tokens, beside) = k.laid(crate::drive::prompt(OWN, long), 0)?;
        let client = admit_with(self.s, (&tokens, GREEDY, beside), self.f.cells, false)?;
        let (_, places) = placed_at(self.f, "a value's record", k.plan)?;
        for i in 0..k.units as usize {
            let from = 1 + i * (k.rows + 1);
            let number = |x: usize| u32::try_from(x).map_err(said("a row"));
            let one = [(client.name, number(from)?, number(from + k.rows)?)];
            let (_, calls) = value_step(self.s, self.f.gpus, k.makes(), &one)?
                .ok_or("an auxiliary input of no other request lies in the store already")?;
            if self.is_record_of(k, &places, &calls, before).is_ok() {
                return leave_all(self.s, [client]);
            }
        }
        Err(format!(
            "{} records in turn, and none on place {before} of the store of values",
            k.units
        ))
    }

    /// **One record for each place of the store of `k`, in turn, by one request that has as many
    /// auxiliary inputs.** The last one is the step that is asked, on the store's last place; its
    /// request sits until [`Engine::leave`]. The others have ended: their numbers and tables are
    /// for the checks that ask for another step of the plan.
    ///
    /// # Errors
    /// The session's; launches that are not the plan's; and a value that went to another place than
    /// the next one.
    pub fn value_steps(&mut self, k: &Kind) -> R<Vec<Setting>> {
        self.restore()?;
        let n = k.units as usize;
        let long = u32::try_from(k.room(n)).map_err(said("a prompt"))?;
        let (tokens, beside) = k.laid(crate::drive::prompt(1, long), 0)?;
        let client = admit_with(self.s, (&tokens, GREEDY, beside), self.f.cells, false)?;
        let (plan, _) = placed_at(self.f, "a value's record", k.plan)?;
        let mut out = vec![];
        for i in 0..n {
            let from = 1 + i * (k.rows + 1);
            let number = |x: usize| u32::try_from(x).map_err(said("a row"));
            let next = [(client.name, number(from)?, number(from + k.rows)?)];
            let went = value_step(self.s, self.f.gpus, k.makes(), &next)?;
            let (made, calls) = went.ok_or(format!(
                "the store has a value that no record made, or no place for value {i}"
            ))?;
            let (_, places) = placed_at(self.f, "a value's record", k.plan)?;
            // Each call has to be the plan's with this place, on every GPU, and not with the one
            // before.
            let unit = i64::try_from(i).map_err(said("a place"))?;
            let told = self.is_record_of(k, &places, &calls, unit)?;
            if k.unit.is_some() && k.units > 1 {
                let other = (unit + 1) % i64::from(k.units);
                if self.is_record_of(k, &places, &calls, other).is_ok() {
                    return Err(
                        "planted: the launches of a value's record pass for those of another place"
                            .into(),
                    );
                }
            }
            say(&format!(
                "a value's record, place {unit}: {}",
                told.join("; ")
            ));
            let done = Half {
                made,
                ..Half::default()
            };
            out.push(self.setting((plan, places), done, vec![1], k.unit.map(|p| (p, unit)))?);
        }
        out.last_mut()
            .ok_or("a store without a place")?
            .clients
            .push(client);
        Ok(out)
    }
}
