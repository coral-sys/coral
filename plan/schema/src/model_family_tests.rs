//! The family of a configuration, found by its `model_type`: one family that reads it is given;
//! none, two and three are refused, and the refusal does not depend on the order of the families.
use crate::config::{model_for, ConfigReader, ConfigValue, ModelError, ModelSpec};
use crate::model::ReferenceModelWire;
use std::collections::BTreeMap;

/// A family: its name, and the `model_type` values it reads.
struct Named(&'static str, &'static [&'static str]);

impl ModelSpec for Named {
    fn name(&self) -> &'static str {
        self.0
    }

    fn model_types(&self) -> &'static [&'static str] {
        self.1
    }

    fn reference(&self, _: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        Err(ModelError::Missing(
            "a reference: these tests only look for the family".into(),
        ))
    }
}

const A: Named = Named("a", &["one", "two", "three"]);
const B: Named = Named("b", &["two", "three"]);
const C: Named = Named("c", &["three"]);

/// The name of the family found among `models`, or the refusal.
fn found(
    models: &[&dyn ModelSpec],
    model_type: Option<ConfigValue>,
) -> Result<&'static str, ModelError> {
    let map = BTreeMap::from_iter(model_type.map(|v| ("model_type".to_string(), v)));
    model_for(models, &mut ConfigReader::new(map)).map(|m| m.name())
}

fn text(s: &str) -> Option<ConfigValue> {
    Some(ConfigValue::Text(s.into()))
}

fn ambiguous(model_type: &str, names: &[&str]) -> Result<&'static str, ModelError> {
    Err(ModelError::AmbiguousModelType(
        model_type.into(),
        names.iter().map(|n| n.to_string()).collect(),
    ))
}

#[test]
fn the_one_family_that_reads_a_model_type_is_found_wherever_it_stands() {
    assert_eq!(found(&[&A, &B, &C], text("one")), Ok("a"));
    assert_eq!(found(&[&C, &B, &A], text("one")), Ok("a"));
}

#[test]
fn a_model_type_that_no_family_reads_is_refused_by_its_value() {
    let refused = |t: &str| {
        Err(ModelError::Unsupported(
            "model_type".into(),
            ConfigValue::Text(t.into()),
        ))
    };
    assert_eq!(found(&[&A, &B, &C], text("four")), refused("four"));
    assert_eq!(found(&[], text("one")), refused("one"));
    // A part of a name, or another case, is another name.
    assert_eq!(found(&[&A], text("on")), refused("on"));
    assert_eq!(found(&[&A], text("One")), refused("One"));
}

#[test]
fn two_or_three_families_are_refused_by_all_their_names_in_any_order() {
    for models in [
        [&A, &B, &C],
        [&A, &C, &B],
        [&B, &A, &C],
        [&B, &C, &A],
        [&C, &A, &B],
        [&C, &B, &A],
    ] {
        let models = models.map(|m| m as &dyn ModelSpec);
        assert_eq!(found(&models, text("two")), ambiguous("two", &["a", "b"]));
        assert_eq!(
            found(&models, text("three")),
            ambiguous("three", &["a", "b", "c"])
        );
    }
}

/// The same family listed twice is two families: the list is wrong, and both entries are named.
#[test]
fn a_family_listed_twice_is_refused() {
    assert_eq!(found(&[&A, &A], text("one")), ambiguous("one", &["a", "a"]));
}

#[test]
fn a_missing_model_type_and_one_that_is_no_text_are_refused() {
    assert_eq!(
        found(&[&A], None),
        Err(ModelError::Missing("model_type".into()))
    );
    for v in [
        ConfigValue::Null,
        ConfigValue::Int(1),
        ConfigValue::List(vec![ConfigValue::Text("one".into())]),
    ] {
        assert_eq!(
            found(&[&A], Some(v.clone())),
            Err(ModelError::Unsupported("model_type".into(), v))
        );
    }
}

/// Finding the family reads `model_type`, so the check that every key was read does not refuse it.
#[test]
fn the_model_type_counts_as_read() {
    let mut config = ConfigReader::new(BTreeMap::from([(
        "model_type".to_string(),
        ConfigValue::Text("one".into()),
    )]));
    assert_eq!(
        config.finish(),
        Err(ModelError::Unread(vec!["model_type".into()]))
    );
    assert!(model_for(&[&A], &mut config).is_ok());
    assert_eq!(config.finish(), Ok(()));
}
