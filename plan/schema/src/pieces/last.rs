//! A read whose source is found through a word of its name: the state that a request leaves, named
//! by its last row, `(-2, starts[r + 1] - 1)`, which a kernel stored row by row, `(-2, t)`. So the
//! source's row is a word of the read. The check lifts the read: the word becomes a coordinate
//! after the read's own, tied to the word by two guards, and each fact that the piece names at the
//! read's own coordinates becomes a guard. This builds the same lifted read and gives it to the
//! search for a read through words ([`Search::old_rows`]).
use super::form::{Form, VarKey};
use super::paged::{atom, coordinates};
use super::{facts, ReadSite, Search, Stored};
use crate::data::*;

impl Search<'_> {
    /// The hint of a read whose name is one word and a term, from one source.
    pub(super) fn by_its_word(
        &self,
        c: usize,
        at: ReadSite,
        read: Stored<'_>,
    ) -> Option<ProofHintWire> {
        let (view, name) = read;
        let [(1, word)] = &name.index.words[..] else {
            return None;
        };
        if name.pin.is_some() || matches!(word.kind, WordKindWire::U64) {
            return None;
        }
        let (word, shift, span) = atom(word)?;
        // The coordinate less the shift is the word.
        let value = Form::var(VarKey::Dim(view.bounds.len() as u64)).plus(-shift)?;
        let is_the_word = [value.with(&word, -1)?, word.with(&value, -1)?];
        let bounds = view
            .bounds
            .iter()
            .cloned()
            .chain([Form::constant(span).linear()])
            .collect();
        let guards = view
            .guards
            .iter()
            .cloned()
            .chain(is_the_word.iter().map(Form::affine))
            .collect();
        let lifted = ViewWire {
            rank: view.rank + 1,
            bounds,
            guards,
            ..view.clone()
        };
        let index = Form::of(&name.index.linear)?.with(&value, 1)?.affine();
        let named = TargetWire {
            index,
            ..name.clone()
        };
        let boxed = facts(
            &ViewWire {
                guards: vec![],
                ..lifted.clone()
            },
            &self.plan.frame.params,
        )?;
        let one = |(src, (stored, target)): &(ValSrcWire, Stored<'_>)| {
            // The pin of a kernel's output says which request a row is of. At a point of the view
            // that is the point's own coordinate, and the view's guards say it.
            let bare = TargetWire {
                pin: None,
                ..(*target).clone()
            };
            let source = (*stored, &bare);
            let sig = coordinates((&lifted, &named), source)?;
            let mut words = vec![word.clone()];
            let own = view.guards.iter().map(Form::of_affine);
            for g in own.chain(source.0.guards.iter().map(|g| Form::of_affine(g)?.at(&sig))) {
                words.extend(
                    g?.terms
                        .into_keys()
                        .filter(|v| matches!(v, VarKey::Word(..)))
                        .map(Form::var),
                );
            }
            // Every word has a value by a fact at the read's own coordinates, so none is left to a
            // fact at another place.
            let said = self.about(c, &words, (view.bounds.len(), &boxed))?;
            let mut read = lifted.clone();
            read.guards
                .extend(said.iter().map(|k| self.conclusion(*k).affine()));
            let (guard, piece) = self.old_rows(c, ((&read, &named), &said), src, source)?;
            guard.is_none().then_some(piece)
        };
        let piece = self.sources(c, name).iter().find_map(one)?;
        Some(ProofHintWire::Pieces {
            unit: at.unit,
            port: at.port,
            guards: vec![],
            pieces: vec![piece],
        })
    }
}
