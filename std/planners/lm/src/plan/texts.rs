//! **The texts of kernels that were read while a model's plans are made** ([`Texts`]): its plans
//! ask the same contracts for their units, thousands of times, and to read a text is dear. Who
//! makes the plans has the list, so what was read goes with it. The plans are made on several
//! threads, so each text is read by the first that asks, and another that asks for the same one
//! waits for it.
use coral_plan_schema::contract_entry::EntryOrigin;
use coral_plan_schema::kernel::{BuiltWire, KernelBuild, NeedWire};
use coral_plan_schema::text_read::TextRead;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// What a text says, or why it says nothing, once it was read.
type Read = Arc<Mutex<Option<Result<Arc<TextRead>, &'static str>>>>;

/// The texts read so far, each by the variant, the numbers and the sizes that it was read for.
#[derive(Default)]
pub(super) struct Texts(Mutex<BTreeMap<EntryOrigin, Read>>);

fn held<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
    of.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Texts {
    /// The contract that `build` gives for `need`.
    ///
    /// # Errors
    ///
    /// The entry has none for it.
    pub(super) fn built(
        &self,
        build: &KernelBuild,
        need: &NeedWire<'_>,
    ) -> Result<BuiltWire, &'static str> {
        let KernelBuild::OfText(text) = build else {
            return build.of(need);
        };
        let origin = (text.origin)(need)?;
        // The list is held only while the place is found, and the place only while its text is
        // read.
        let place = held(&self.0).entry(origin).or_default().clone();
        let read = held(&place)
            .get_or_insert_with(|| (text.read)(need).map(Arc::new))
            .clone()?;
        (text.built)(&read, need)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::contract_entry::EntryVariant;
    use coral_plan_schema::data::{AffineWire, ContractWire, LinearWire, PolicyWire};
    use coral_plan_schema::ids::ParamIxWire;
    use coral_plan_schema::kernel::{BatchBucketWire, ItemFormWire, PartNeedWire, TextEntry};

    /// A text that says nothing but the name of its build.
    fn text(build: &'static str) -> TextRead {
        let linear = LinearWire {
            constant: 1,
            terms: vec![],
            stride_terms: vec![],
        };
        TextRead {
            contract: ContractWire {
                events: vec![],
                items: AffineWire {
                    linear,
                    words: vec![],
                },
                inputs: vec![],
                body: vec![],
                outputs: vec![],
            },
            builds: vec![build],
            said: EntryVariant {
                ops: vec![],
                buffers: vec![],
                copied: vec![],
                keyed: None,
                keys: vec![],
                formats: vec![],
                for_value: vec![],
                origin: None,
            },
            once: 0,
        }
    }

    fn origin(name: &'static str, variant: usize, number: u64, need: &NeedWire<'_>) -> EntryOrigin {
        EntryOrigin {
            name,
            variant,
            params: vec![ParamIxWire(number)],
            args: vec![need.bucket.tokens as usize],
        }
    }

    /// Texts that differ in the name, the variant, a number or a size are each read, once; a
    /// refusal is a text's answer too.
    #[test]
    fn each_text_is_read_once_and_answers_for_itself_alone() {
        const TWICE: fn(&NeedWire<'_>) -> Result<TextRead, &'static str> = |_| Err("read twice");
        let policy = PolicyWire {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        };
        let need = |tokens| NeedWire {
            policy: &policy,
            leaves: &[],
            target: String::new(),
            ops: vec![],
            bucket: BatchBucketWire {
                requests: 1,
                tokens,
            },
            max_picked_tokens: 1,
            item: ItemFormWire::Row,
            part: PartNeedWire::Whole,
            state_layout: None,
            second_state_layout: None,
            params: vec![],
            rank: 0,
            device: 0,
            ranks: vec![0],
        };
        // Each answers with its text's name, by the way of a refusal.
        let entry = |origin, read| TextEntry {
            origin,
            read,
            built: |read, _| Err(read.builds[0]),
            made: |_| Ok(()),
        };
        let all = [
            (
                entry(|n| Ok(origin("a", 0, 0, n)), |_| Ok(text("first"))),
                8,
                "first",
            ),
            (
                entry(|n| Ok(origin("b", 0, 0, n)), |_| Ok(text("name"))),
                8,
                "name",
            ),
            (
                entry(|n| Ok(origin("a", 1, 0, n)), |_| Ok(text("variant"))),
                8,
                "variant",
            ),
            (
                entry(|n| Ok(origin("a", 0, 1, n)), |_| Ok(text("number"))),
                8,
                "number",
            ),
            (
                entry(|n| Ok(origin("a", 0, 0, n)), |_| Ok(text("size"))),
                16,
                "size",
            ),
            (
                entry(|n| Ok(origin("c", 0, 0, n)), |_| Err("refused")),
                8,
                "refused",
            ),
        ];
        let texts = Texts::default();
        let said = |entry, tokens| {
            texts
                .built(&KernelBuild::OfText(entry), &need(tokens))
                .err()
        };
        for (entry, tokens, name) in all {
            assert_eq!(said(entry, tokens), Some(name));
        }
        for (entry, tokens, name) in all {
            let again = TextEntry {
                read: TWICE,
                ..entry
            };
            assert_eq!(said(again, tokens), Some(name));
        }
    }
}
