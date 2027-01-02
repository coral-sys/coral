//! **A kernel of a card as its declaration gives it** ([`of_card`]). Plain Rust: which text it is,
//! at which sizes, and which half of a contract that is cut in two. The order of its lists, its
//! digests and that a half is one of its text are proved (`sorted.rs`, `halves.rs`).
use crate::halves::{half_declared, ContractRow};
use crate::sorted::declared;
use crate::swaps::swaps_of;
use coral_plan_schema::declared::{CardKernel, DeclaredWire, ONCE};
use coral_plan_schema::once::cut;

/// The kernel `name` of `card` at `variant` and `args`, with the launch digests of `digest_of`, its
/// lists in the one order that a plan's contracts have (`declared` of `sorted.rs`, proved). Of a
/// variant whose first launches may run once in a step the name with [`ONCE`] behind it is those
/// alone, and the plain name the rest. `None`: no such kernel or row, one that no plan may run, a
/// size below 1 or above its most, one that the text refuses, a build without a digest, or first
/// launches that cannot stand alone (`half_declared` of `halves.rs`).
#[must_use]
pub fn of_card(
    card: &[CardKernel],
    digest_of: fn(&str) -> Option<[u8; 32]>,
    name: &str,
    variant: u64,
    args: &[i64],
) -> Option<DeclaredWire> {
    let (name, alone) = name.strip_suffix(ONCE).map_or((name, false), |n| (n, true));
    let k = card.iter().find(|k| k.text.name == name)?;
    if k.without.contains(&variant)
        || args.len() != k.most.len()
        || args
            .iter()
            .zip(k.most)
            .any(|(n, most)| !(1..=*most).contains(n))
    {
        return None;
    }
    let mut out = (k.text.declared)(variant, args)?;
    let digests: Vec<[u8; 32]> = out
        .builds
        .iter()
        .map(|b| digest_of(b))
        .collect::<Option<_>>()?;
    // First the order, then the cut: a plan builder does the same before it puts its own numbers
    // in, and sorts nothing afterwards.
    let order = swaps_of(&out.contract).ok()?;
    // What a cut gives is a proposal: the half is made of the text's own launches and held against
    // the text ([`half_declared`]).
    if out.once_launches > 0 {
        let whole = declared(out.contract.clone(), &order, &digests).ok()?;
        let (first, rest) = cut(whole, out.once_launches).ok()?;
        let text = ContractRow {
            contract: out.contract,
            builds: out.builds,
            masked: out.masked,
            own_reads: out.own_reads,
            uses: out.buffers.iter().map(|b| b.usage).collect(),
        };
        let half = half_declared(
            text,
            &order,
            &digests,
            out.once_launches,
            (first, rest),
            alone,
        );
        let half = half.ok()?;
        out.contract = half.contract;
        out.builds = half.builds;
        out.masked = half.masked;
        out.own_reads = half.own_reads;
        for (b, usage) in out.buffers.iter_mut().zip(half.uses) {
            b.usage = usage;
        }
    } else if alone {
        return None;
    } else {
        out.contract = declared(out.contract, &order, &digests).ok()?;
    }
    Some(out)
}

#[cfg(test)]
#[path = "card_tests.rs"]
mod tests;
