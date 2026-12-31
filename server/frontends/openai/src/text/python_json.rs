//! The `tojson` filter that transformers gives a chat template: Python's `json.dumps(value,
//! ensure_ascii=False)`. It writes a space after each comma and colon, keeps the keys in the
//! value's own order, and writes no HTML escapes, which Jinja2's and minijinja's own filters would.
use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Error, ErrorKind, Value};

fn refused(why: String) -> Error {
    Error::new(ErrorKind::InvalidOperation, why)
}

/// The filter. transformers' own also takes `ensure_ascii`, `indent`, `separators` and `sort_keys`.
/// A template may write out the default of each, as in `tojson(indent=none)`. One that asks for
/// another form is refused, not ignored.
pub(super) fn tojson(value: &Value, form: Kwargs) -> Result<String, Error> {
    for name in ["ensure_ascii", "sort_keys"] {
        if form.get::<Option<bool>>(name)? == Some(true) {
            return Err(refused(format!("tojson: {name} is not served")));
        }
    }
    for name in ["indent", "separators"] {
        if let Some(asked) = form.get::<Option<Value>>(name)? {
            return Err(refused(format!("tojson: {name}={asked} is not served")));
        }
    }
    form.assert_all_used()?;
    let mut out = String::new();
    write_value(value, &mut out)?;
    Ok(out)
}

fn write_value(v: &Value, out: &mut String) -> Result<(), Error> {
    match v.kind() {
        ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number if v.is_integer() => out.push_str(&v.to_string()),
        ValueKind::Number => out.push_str(&float(f64::try_from(v.clone())?)?),
        ValueKind::String => string(v.as_str().unwrap_or_default(), out),
        ValueKind::Seq | ValueKind::Iterable => {
            out.push('[');
            for (i, x) in v.try_iter()?.enumerate() {
                out.push_str(if i == 0 { "" } else { ", " });
                write_value(&x, out)?;
            }
            out.push(']');
        }
        ValueKind::Map => {
            out.push('{');
            for (i, key) in v.try_iter()?.enumerate() {
                out.push_str(if i == 0 { "" } else { ", " });
                let name = key
                    .as_str()
                    .ok_or_else(|| refused(format!("tojson: the key {key} is no string")))?;
                string(name, out);
                out.push_str(": ");
                write_value(&v.get_item(&key)?, out)?;
            }
            out.push('}');
        }
        kind => return Err(refused(format!("tojson: a value of kind {kind}"))),
    }
    Ok(())
}

/// Python's `repr` of a float. Rust's `{:?}` writes the same digits and switches to an exponent at
/// the same sizes, but writes `1e-5` where Python writes `1e-05`, and `1e16` where Python writes
/// `1e+16`.
fn float(x: f64) -> Result<String, Error> {
    if !x.is_finite() {
        return Err(refused(format!("tojson: the number {x}")));
    }
    let text = format!("{x:?}");
    Ok(match text.split_once('e') {
        None => text,
        Some((digits, power)) => {
            let (sign, power) = power.strip_prefix('-').map_or(('+', power), |p| ('-', p));
            format!("{digits}e{sign}{power:0>2}")
        }
    })
}

fn string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if u32::from(c) < 0x20 => {
                out.push_str("\\u00");
                out.extend(
                    [u32::from(c) / 16, u32::from(c) % 16]
                        .into_iter()
                        .filter_map(|d| char::from_digit(d, 16)),
                );
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(v: Value) -> String {
        tojson(&v, Kwargs::from_iter::<[(&str, Value); 0]>([])).unwrap()
    }

    /// What Python 3.12's `json.dumps(x, ensure_ascii=False)` writes for the same values.
    #[test]
    fn writes_as_python_does() {
        let list = [
            Value::from(1),
            Value::from(-2.0),
            Value::from(true),
            Value::from(()),
            Value::from("é</a>&'"),
        ];
        assert_eq!(
            json(Value::from(list.to_vec())),
            "[1, -2.0, true, null, \"é</a>&'\"]"
        );
        assert_eq!(
            json(Value::from("\"\\\n\r\t\u{8}\u{c}\u{1}\u{7f}")),
            "\"\\\"\\\\\\n\\r\\t\\b\\f\\u0001\u{7f}\""
        );
        let floats = [
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e300, "1.5e+300"),
            (0.1, "0.1"),
        ];
        for (x, want) in floats {
            assert_eq!(json(Value::from(x)), want);
        }
    }

    /// **A template that writes out the default form gets it**, as `json.dumps` gives for these
    /// values.
    #[test]
    fn the_default_form_may_be_written_out() {
        let defaults = [
            ("ensure_ascii", Value::from(false)),
            ("indent", Value::from(())),
            ("separators", Value::from(())),
            ("sort_keys", Value::from(false)),
        ];
        let list = Value::from(vec![1, 2]);
        for (key, value) in &defaults {
            let text = tojson(&list, Kwargs::from_iter([(*key, value.clone())]));
            assert_eq!(text.expect(key), "[1, 2]");
        }
        assert_eq!(
            tojson(&list, Kwargs::from_iter(defaults)).expect("all of them"),
            "[1, 2]"
        );
    }

    #[test]
    fn another_form_is_refused() {
        let others = [
            ("ensure_ascii", Value::from(true)),
            ("indent", Value::from(4)),
            ("indent", Value::from(0)),
            ("separators", Value::from(vec![",", ":"])),
            ("sort_keys", Value::from(true)),
            ("no_such_name", Value::from(())),
        ];
        for (key, value) in others {
            assert!(
                tojson(&Value::from(1), Kwargs::from_iter([(key, value)])).is_err(),
                "{key}"
            );
        }
        assert!(tojson(
            &Value::from(f64::NAN),
            Kwargs::from_iter::<[(&str, Value); 0]>([])
        )
        .is_err());
        assert!(tojson(
            &Value::UNDEFINED,
            Kwargs::from_iter::<[(&str, Value); 0]>([])
        )
        .is_err());
    }
}
