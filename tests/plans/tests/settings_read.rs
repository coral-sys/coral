//! **No target passes over a setting of `config.json` in silence.** A key that a model does not
//! know may say that it is another model than the one whose graph is proved. So the start of each
//! target refuses it by its name, as `coral pin` does, and a key that says two things too.
//!
//! A start asks `Application::model` for its model (`server/startup`), and that is
//! `TokenFamily::read` of the published text. A family that reads the text by a way of its own,
//! with a drafter for one, has to end in `ConfigReader::finish` as the others do. That the list has
//! every target is asked by `every_target_is_asked` (`written_targets.rs`).
use coral_plan_schema::config::ModelError;
use coral_plan_schema::read_config::read_config;
use coral_server_startup::Application;

#[path = "../support/as_started.rs"]
#[allow(
    dead_code,
    reason = "the list of targets with their published settings alone"
)]
mod as_started;
use as_started::TARGETS;

/// What `target` says of `text`, a whole `config.json`.
fn said(target: &Application, text: &str) -> Result<Option<ModelError>, String> {
    let source =
        read_config(text.as_bytes()).map_err(|e| format!("{}: {e:?}: {text}", target.name))?;
    Ok(target.model.read(source).err())
}

/// What `target` says of `config` with `more` in front of its first key.
fn with(target: &Application, config: &str, more: &str) -> Result<Option<ModelError>, String> {
    said(target, &config.replacen('{', &format!("{{{more},"), 1))
}

/// The first setting that `config` has inside of an object, by its whole name, and its value as it
/// is written there.
fn inside_an_object(config: &str) -> Option<(String, &str)> {
    let (before, inside) = config.split_at(1).1.split_once('{')?;
    let object = before.rsplit('"').nth(1)?;
    let (key, value) = inside.split_once(':')?;
    Some((
        format!("{object}.{}", key.trim().trim_matches('"')),
        value.split([',', '}']).next()?.trim(),
    ))
}

/// The objects of `config`, the whole one first, each by its whole name,
/// `text_config.rope_scaling`, and the place behind its brace.
fn objects(config: &str) -> Vec<(String, usize)> {
    assert!(
        !config.contains('\\'),
        "no string of a published file has an escape, and this reads none"
    );
    let (mut out, mut path): (Vec<(String, usize)>, Vec<&str>) = (vec![], vec![]);
    // The last string, which names what opens behind it, and where the one begins that is open now.
    let (mut last, mut open) = ("", None);
    for (at, c) in config.char_indices() {
        match (c, open) {
            ('"', None) => open = Some(at + 1),
            ('"', Some(from)) => (last, open) = (&config[from..at], None),
            ('{', None) => {
                path.push(last);
                out.push((path[1..].join("."), at + 1));
            }
            ('}', None) => {
                path.pop();
            }
            _ => {}
        }
    }
    out
}

/// Of each target: a key that nobody reads is refused by its whole name, at the top and in every
/// object of the file, where it stands in the object itself.
#[test]
fn a_setting_that_nobody_reads_is_refused_by_every_target() -> Result<(), String> {
    const KEY: &str = "a_setting_that_nobody_reads";
    for (target, config) in TARGETS {
        assert_eq!(
            said(target, config)?,
            None,
            "{} reads the published settings",
            target.name
        );
        let objects = objects(config);
        assert!(
            objects.len() > 1,
            "{}: its settings have no object",
            target.name
        );
        for (name, behind) in objects {
            let (before, rest) = config.split_at(behind);
            let comma = if rest.trim_start().starts_with('}') {
                ""
            } else {
                ","
            };
            let key = if name.is_empty() {
                KEY.to_string()
            } else {
                format!("{name}.{KEY}")
            };
            let said = said(target, &format!("{before}\"{KEY}\": 2{comma}{rest}"))?;
            assert_eq!(said, Some(ModelError::Unread(vec![key])), "{}", target.name);
        }
    }
    Ok(())
}

/// Of each target: a setting that stands in its object, and once more outside by its whole name.
/// The reader of the file takes both; the model has to ask.
#[test]
fn a_setting_that_stands_twice_is_refused_by_every_target() -> Result<(), String> {
    for (target, config) in TARGETS {
        let (key, value) = inside_an_object(config)
            .ok_or(format!("{}: no setting inside of an object", target.name))?;
        let said = with(target, config, &format!("\"{key}\": {value}"))?;
        assert_eq!(said, Some(ModelError::Twice(vec![key])), "{}", target.name);
    }
    Ok(())
}

/// Which objects a file has and where: nested ones by their whole name, and none for a brace in a
/// string.
#[test]
fn every_object_is_found_by_its_whole_name() {
    let config = r#"{"a": 1, "b": {"c": "{", "d": {"e": [1, 2]}, "f": {}}, "g": {"h": 2}}"#;
    let found = objects(config);
    let names: Vec<&str> = found.iter().map(|(name, _)| &name[..]).collect();
    assert_eq!(names, ["", "b", "b.d", "b.f", "g"]);
    let behind: Vec<&str> = found.iter().map(|(_, at)| &config[*at..*at + 3]).collect();
    assert_eq!(behind, [r#""a""#, r#""c""#, r#""e""#, "}},", r#""h""#]);
    let count = |name: &str| {
        TARGETS
            .iter()
            .find(|(t, _)| t.name == name)
            .map(|(_, config)| objects(config).len())
    };
    assert_eq!(
        (
            count("mi210"),
            count("mi210-gemma3"),
            count("h100-qwen36-fp8-mtp")
        ),
        (Some(2), Some(4), Some(5))
    );
}
