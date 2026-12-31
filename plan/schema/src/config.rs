//! A model's configuration, and the model it describes. A [`ModelSpec`] turns a `config.json` into
//! the reference graph, the rows that say what its ops, formats and decode rules are, and the
//! checkpoint tensor of each weight. It proves nothing: the graph **is** the reference, so it is
//! reviewed against the model authors' code, and the claim is about it.
use crate::model::ReferenceModelWire;
use std::collections::{BTreeMap, BTreeSet};

/// One value of a model configuration. The caller parses the file; this crate reads no JSON.
#[derive(Clone, PartialEq, Debug)]
pub enum ConfigValue {
    /// `null`.
    Null,
    /// A boolean.
    Bool(bool),
    /// An integer.
    Int(i64),
    /// A number with a fraction or an exponent.
    Real(f64),
    /// A string.
    Text(String),
    /// An array.
    List(Vec<ConfigValue>),
    /// An object.
    Map(BTreeMap<String, ConfigValue>),
}

/// Why a model refused a configuration.
#[derive(Clone, PartialEq, Debug)]
pub enum ModelError {
    /// A key the model needs is missing.
    Missing(String),
    /// A key holds a value of another type than the model reads.
    WrongType(String),
    /// A key holds a value the model does not implement.
    Unsupported(String, ConfigValue),
    /// The `model_type` that two or more families read, and the name of each, sorted. Choosing one
    /// of them would choose the reference by the order of a list.
    AmbiguousModelType(String, Vec<String>),
    /// Keys no part of the model read, sorted. An ignored setting would change what the reference
    /// means.
    Unread(Vec<String>),
    /// Keys given twice once nested keys are joined with dots (`{"a": {"b": 1}, "a.b": 2}`),
    /// sorted: one of the two values would be dropped in silence.
    Twice(Vec<String>),
}

/// Reads a configuration and remembers which keys were read. Keys of nested objects are joined with
/// dots.
#[derive(Clone, PartialEq, Debug)]
pub struct ConfigReader {
    /// Every value, under its dotted key.
    values: BTreeMap<String, ConfigValue>,
    /// The keys that were read.
    read: BTreeSet<String>,
    /// The keys that two entries reach.
    twice: BTreeSet<String>,
}

impl ConfigReader {
    /// A reader of one parsed configuration. A key that two entries reach once joined with dots is
    /// kept for [`ConfigReader::finish`] to refuse.
    pub fn new(config: BTreeMap<String, ConfigValue>) -> ConfigReader {
        let (mut values, mut twice) = (BTreeMap::new(), BTreeSet::new());
        flatten("", config, &mut values, &mut twice);
        ConfigReader {
            values,
            read: BTreeSet::new(),
            twice,
        }
    }

    /// The value of `key`, if the configuration has it. Either way the key counts as read.
    pub fn get(&mut self, key: &str) -> Option<&ConfigValue> {
        self.read.insert(key.to_string());
        self.values.get(key)
    }

    /// An integer that is not negative.
    pub fn size(&mut self, key: &str) -> Result<u64, ModelError> {
        match self.get(key) {
            Some(ConfigValue::Int(n)) => {
                u64::try_from(*n).map_err(|_| ModelError::WrongType(key.into()))
            }
            Some(_) => Err(ModelError::WrongType(key.into())),
            None => Err(ModelError::Missing(key.into())),
        }
    }

    /// A number, written as an integer or not.
    pub fn real(&mut self, key: &str) -> Result<f64, ModelError> {
        match self.get(key) {
            Some(ConfigValue::Real(x)) => Ok(*x),
            Some(ConfigValue::Int(n)) => Ok(*n as f64),
            Some(_) => Err(ModelError::WrongType(key.into())),
            None => Err(ModelError::Missing(key.into())),
        }
    }

    /// A number that must be a whole number, written as an integer or not.
    pub fn whole(&mut self, key: &str) -> Result<u64, ModelError> {
        let x = self.real(key)?;
        if x >= 0.0 && x.fract() == 0.0 && x < 9.0e15 {
            Ok(x as u64)
        } else {
            Err(ModelError::Unsupported(key.into(), ConfigValue::Real(x)))
        }
    }

    /// A positive number as an exact fraction with a power-of-ten denominator (`1e-05` is
    /// 1/100000).
    pub fn fraction(&mut self, key: &str) -> Result<(u64, u64), ModelError> {
        let x = self.real(key)?;
        let mut den: u64 = 1;
        for _ in 0..13 {
            let num = (x * den as f64).round();
            if x > 0.0
                && (1.0..9.0e15).contains(&num)
                && ((num / den as f64) - x).abs() <= x * 1e-12
            {
                return Ok((num as u64, den));
            }
            den *= 10;
        }
        Err(ModelError::Unsupported(key.into(), ConfigValue::Real(x)))
    }

    /// `key` is absent or holds one of `accepted`; any other value is one the model does not
    /// implement.
    pub fn expect(&mut self, key: &str, accepted: &[ConfigValue]) -> Result<(), ModelError> {
        match self.get(key) {
            Some(v) if !accepted.contains(v) => Err(ModelError::Unsupported(key.into(), v.clone())),
            _ => Ok(()),
        }
    }

    /// Keys that say nothing about what the model computes (the name of a class, the version of a
    /// tool).
    pub fn ignore(&mut self, keys: &[&str]) {
        for k in keys {
            self.read.insert(k.to_string());
        }
    }

    /// This configuration without the keys that begin with `prefix`, unread: what one of two
    /// networks is told where both have their settings in one file.
    #[must_use]
    pub fn without(mut self, prefix: &str) -> ConfigReader {
        self.values.retain(|k, _| !k.starts_with(prefix));
        self
    }

    /// Every key was read, and none was given twice.
    pub fn finish(&self) -> Result<(), ModelError> {
        if !self.twice.is_empty() {
            return Err(ModelError::Twice(self.twice.iter().cloned().collect()));
        }
        let unread: Vec<String> = self
            .values
            .keys()
            .filter(|k| !self.read.contains(*k))
            .cloned()
            .collect();
        if unread.is_empty() {
            Ok(())
        } else {
            Err(ModelError::Unread(unread))
        }
    }
}

/// Every leaf of `map`, under its dotted key, and in `twice` each key reached a second time. An
/// empty object is a leaf, so it is not lost.
fn flatten(
    prefix: &str,
    map: BTreeMap<String, ConfigValue>,
    out: &mut BTreeMap<String, ConfigValue>,
    twice: &mut BTreeSet<String>,
) {
    for (k, v) in map {
        let key = if prefix.is_empty() {
            k
        } else {
            format!("{prefix}.{k}")
        };
        match v {
            ConfigValue::Map(m) if !m.is_empty() => flatten(&key, m, out, twice),
            v => {
                if out.insert(key.clone(), v).is_some() {
                    twice.insert(key);
                }
            }
        }
    }
}

/// A model family.
pub trait ModelSpec {
    /// The family's name in a refusal, for the one who runs the server. It chooses nothing.
    fn name(&self) -> &'static str;

    /// The `model_type` values this family reads.
    fn model_types(&self) -> &'static [&'static str];

    /// The reference model of a configuration. Call [`reference_of`], which also refuses a key the
    /// model did not read.
    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError>;
}

/// The reference model of a configuration, refusing any key the model did not read.
pub fn reference_of(
    model: &dyn ModelSpec,
    config: &mut ConfigReader,
) -> Result<ReferenceModelWire, ModelError> {
    let g = model.reference(config)?;
    config.finish()?;
    Ok(g)
}

/// The one of `models` that reads the `model_type` of `config`. Refused: no `model_type`, one that
/// no family reads, and one that two or more read, whatever their order.
pub fn model_for<'a>(
    models: &[&'a dyn ModelSpec],
    config: &mut ConfigReader,
) -> Result<&'a dyn ModelSpec, ModelError> {
    let key = "model_type";
    let model_type = match config.get(key) {
        Some(ConfigValue::Text(t)) => t.as_str(),
        Some(v) => return Err(ModelError::Unsupported(key.into(), v.clone())),
        None => return Err(ModelError::Missing(key.into())),
    };
    let found: Vec<_> = models
        .iter()
        .copied()
        .filter(|m| m.model_types().contains(&model_type))
        .collect();
    match found[..] {
        [] => Err(ModelError::Unsupported(
            key.into(),
            ConfigValue::Text(model_type.into()),
        )),
        [one] => Ok(one),
        _ => {
            let mut names: Vec<String> = found.iter().map(|m| m.name().to_string()).collect();
            names.sort();
            Err(ModelError::AmbiguousModelType(model_type.into(), names))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{GraphWire, HistoryWire};
    use crate::model::ModelWire;

    /// A model that reads its width and accepts one activation.
    struct Tiny(&'static [&'static str]);

    impl ModelSpec for Tiny {
        fn name(&self) -> &'static str {
            "tiny"
        }

        fn model_types(&self) -> &'static [&'static str] {
            self.0
        }

        fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
            let width = config.size("text.width")?;
            config.expect("act", &[ConfigValue::Text("silu".into())])?;
            config.ignore(&["version"]);
            let graph = GraphWire {
                nodes: vec![],
                kinds: vec![],
                laws: vec![],
                parts: vec![],
                stages: vec![],
                lens: vec![width],
                hist: HistoryWire {
                    pad: None,
                    padded: vec![],
                },
            };
            let data = ModelWire {
                graph,
                ops: vec![],
                decode: vec![],
                weights: vec![],
                leaves: vec![],
            };
            Ok(ReferenceModelWire {
                data,
                codecs: vec![],
            })
        }
    }

    fn config(more: &[(&str, ConfigValue)]) -> ConfigReader {
        let text = ConfigValue::Map(BTreeMap::from([(
            "width".to_string(),
            ConfigValue::Int(64),
        )]));
        let mut map = BTreeMap::from([("text".to_string(), text)]);
        map.extend(more.iter().map(|(k, v)| (k.to_string(), v.clone())));
        ConfigReader::new(map)
    }

    fn refusal(more: &[(&str, ConfigValue)]) -> Option<ModelError> {
        reference_of(&Tiny(&["tiny"]), &mut config(more)).err()
    }

    /// A nested key and a dotted key that name one setting: refused, whichever the reader would
    /// have kept.
    #[test]
    fn a_key_given_nested_and_dotted_is_refused() {
        let dotted = ("text.width", ConfigValue::Int(32));
        assert_eq!(
            refusal(&[dotted]),
            Some(ModelError::Twice(vec!["text.width".into()]))
        );
    }

    /// A number too large for the word it is written in is refused, never cut to the largest word.
    #[test]
    fn a_fraction_is_exact_or_refused() {
        let read = |x: f64| config(&[("eps", ConfigValue::Real(x))]).fraction("eps");
        assert_eq!(
            (read(1e-5), read(0.01), read(1e-6), read(2.5)),
            (
                Ok((1, 100_000)),
                Ok((1, 100)),
                Ok((1, 1_000_000)),
                Ok((25, 10))
            )
        );
        for x in [0.0, -1e-5, 1e30, 9.0e15, 1e-14, f64::INFINITY, f64::NAN] {
            assert!(
                matches!(read(x), Err(ModelError::Unsupported(k, _)) if k == "eps"),
                "{x}"
            );
        }
    }

    #[test]
    fn a_configuration_read_whole_is_accepted() {
        let g = reference_of(
            &Tiny(&["tiny"]),
            &mut config(&[("version", ConfigValue::Int(4))]),
        )
        .expect("accepted");
        assert_eq!(g.data.graph.lens, vec![64]);
    }

    #[test]
    fn an_unread_key_is_refused() {
        assert_eq!(
            refusal(&[("scaling", ConfigValue::Null)]),
            Some(ModelError::Unread(vec!["scaling".into()]))
        );
    }

    #[test]
    fn a_value_the_model_does_not_implement_is_refused() {
        let gelu = ConfigValue::Text("gelu".into());
        assert_eq!(
            refusal(&[("act", gelu.clone())]),
            Some(ModelError::Unsupported("act".into(), gelu))
        );
    }

    #[test]
    fn a_missing_or_negative_size_is_refused() {
        let mut c = config(&[("n", ConfigValue::Int(-1))]);
        assert_eq!(c.size("n"), Err(ModelError::WrongType("n".into())));
        assert_eq!(c.size("m"), Err(ModelError::Missing("m".into())));
    }
}
