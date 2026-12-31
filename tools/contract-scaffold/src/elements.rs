//! **What a build's pointers are to** ([`typed`]): the number format of the values at each, where a
//! file beside the build says it.
//!
//! Three witnesses say it, and each that speaks is asked:
//! - The build's own spec, `specs/<entry>.json`. That of a Triton kernel has typed parameters
//!   (`"*bf16:16"`): Triton compiles a kernel from them. Another one may have a `family` block with
//!   lines `param NAME buf USE FORMAT ..`. The manifest's `param NAME ptr 16` is a multiple alone.
//! - This project's declaration of the kernel ([`Declaration`]).
//! - The symbol of a kernel from C++, which has the types of its arguments ([`arguments`]).
//!
//! Two that speak of one pointer must agree, or the generator stops and names both. A C++ type that
//! says a width and no format, as `uint16_t *`, which our own sources write for bf16, is no answer.
//! A pointer without one stays untyped: no contract is asked what its buffer holds, and the build's
//! comment in the table says so.
use super::declared::Declaration;
use super::signature::{arguments, Argument};
use super::{text, BuildEntry, Param};
use coral_kernel_manifest::{parse_manifest, CodeForm};
use serde_json::Value;

/// The kind of a pointer that no file types.
pub const UNTYPED: &str = "Ptr";

/// Triton's word for a format that no contract can give. A pointer to it stays untyped, and the
/// build is named for it.
const NO_CONTRACT: &str = "fp64";

/// The table's format for a word of a manifest or of Triton. A Triton boolean is a byte.
pub fn format_of(word: &str) -> Option<&'static str> {
    Some(match word {
        "bf16" => "bf16",
        "f16" | "fp16" => "f16",
        "f32" | "fp32" => "f32",
        "fp8e4m3" | "fp8e4nv" => "fp8_e4m3",
        "fp8e5" | "fp8e5m2" => "fp8_e5m2",
        "i32" => "i32",
        "u32" => "u32",
        "i64" => "i64",
        "u64" => "u64",
        "i8" => "i8",
        "u8" | "i1" | "u1" => "u8",
        _ => return None,
    })
}

/// The table's format for a C++ type that a kernel takes a pointer to; none for one that says no
/// format. A type that is not here stops the generator, so that a new one is looked at.
const CPP: [(&str, Option<&str>); 14] = [
    ("__hip_bfloat16", Some("bf16")),
    ("__nv_bfloat16", Some("bf16")),
    ("c10::BFloat16", Some("bf16")),
    ("c10::Float8_e4m3fn", Some("fp8_e4m3")),
    ("float", Some("f32")),
    ("int", Some("i32")),
    ("unsigned char", Some("u8")),
    ("unsigned int", Some("u32")),
    ("long", Some("i64")),
    ("bool", Some("u8")),
    // Two bytes of any format, and bytes.
    ("unsigned short", None),
    ("void", None),
    // Structs of a collective, whose fields the table does not have.
    ("vllm::RankData", None),
    ("vllm::Signal", None),
];

/// What one witness says of a build's pointers.
struct Witness {
    /// Who it is, as a message names it.
    by: String,
    /// Each pointer that it speaks of, with the table's format; none where it says that there is
    /// one without a word for it.
    says: Vec<(String, Option<&'static str>)>,
}

/// `word` as the table's format; none for one that no contract can give.
fn known(name: &str, word: &str) -> Result<Option<&'static str>, String> {
    if word == NO_CONTRACT {
        return Ok(None);
    }
    format_of(word)
        .map(Some)
        .ok_or(format!("{name}: the table has no format `{word}`"))
}

/// Each pointer that a spec types, with the word it uses: a Triton spec in its parameters, another
/// one in its `family` block, if it has one.
fn in_spec(spec: &str) -> Result<Vec<(String, String)>, String> {
    // A float over every bound is `Infinity` in Python's files, and JSON has no word for it.
    let spec: Value = serde_json::from_str(&spec.replace(": Infinity", ": null"))
        .map_err(|e| format!("its spec does not parse: {e}"))?;
    if spec["compiler"] != "triton" {
        let of = |line: &Value| match line.as_str()?.split_whitespace().collect::<Vec<_>>()[..] {
            ["param", name, "buf", _, word, ..] => Some((name.to_string(), word.to_string())),
            _ => None,
        };
        return Ok(spec["family"]
            .as_array()
            .map_or(vec![], |lines| lines.iter().filter_map(of).collect()));
    }
    let params = spec["params"]
        .as_object()
        .ok_or("its Triton spec has no `params`")?;
    let of = |(name, word): (&String, &Value)| {
        let word = word.as_str()?.strip_prefix('*')?;
        Some((
            name.clone(),
            word.split(':').next().unwrap_or_default().to_string(),
        ))
    };
    Ok(params.iter().filter_map(of).collect())
}

/// What the symbol of `e` says of its pointers, by the names of the manifest's parameters; none for
/// a symbol without the types.
fn in_symbol(e: &BuildEntry, manifest: &[u8]) -> Result<Option<Witness>, String> {
    let m = parse_manifest(manifest).map_err(|e| format!("does not parse: {e:?}"))?;
    let CodeForm::Kernel(k) = &m.code else {
        return Ok(None);
    };
    let Some(all) = arguments(text(manifest, k.symbol)?) else {
        return Ok(None);
    };
    let names = m
        .params
        .iter()
        .map(|p| text(manifest, p.name))
        .collect::<Result<Vec<_>, _>>()?;
    if all.len() != names.len() {
        return Err(format!(
            "the symbol states {} arguments, the manifest {}",
            all.len(),
            names.len()
        ));
    }
    let mut says = vec![];
    for (name, argument) in names.into_iter().zip(all) {
        let Argument::To(cpp) = argument else {
            continue;
        };
        let (_, format) = CPP.iter().find(|(name, _)| *name == cpp).ok_or(format!(
            "{name}: a pointer to `{cpp}`, a C++ type that the generator does not know"
        ))?;
        // The manifest says of some that no launch passes them: the table has a null pointer there.
        if e.params.iter().any(|p| p.name == name && p.kind == UNTYPED) {
            says.push((name.to_string(), *format));
        }
    }
    Ok(Some(Witness {
        by: "the symbol".into(),
        says,
    }))
}

/// Refuses a witness that is of another build: it types a pointer that `e` does not take, or types
/// some and forgets one.
fn of_this_build(e: &BuildEntry, w: &Witness) -> Result<(), String> {
    for (name, format) in &w.says {
        if let Some(format) = format.filter(|_| {
            !e.params
                .iter()
                .any(|p| p.name == *name && p.kind == UNTYPED)
        }) {
            return Err(format!(
                "{name}: {} types it `{format}`, and the build takes no such pointer",
                w.by
            ));
        }
    }
    // A pointer in a struct has a witness of its own, the compiler: `struct_elements`.
    let pointers = e
        .params
        .iter()
        .filter(|p| p.kind == UNTYPED && p.field.is_none());
    let forgotten = pointers.filter(|p| w.says.iter().all(|(name, _)| *name != p.name));
    let forgotten: Vec<&str> = forgotten.map(|p| p.name.as_str()).collect();
    if !forgotten.is_empty() {
        let names = forgotten.join(", ");
        return Err(format!(
            "{names}: {} types the other pointers of the build, and not these",
            w.by
        ));
    }
    Ok(())
}

/// Whether two witnesses say the same: one format, or whole numbers of one width, of which one has
/// a sign and one none.
fn agree(a: &str, b: &str) -> bool {
    a == b
        || [["i32", "u32"], ["i64", "u64"], ["i8", "u8"]]
            .iter()
            .any(|of| of.contains(&a) && of.contains(&b))
}

/// Gives each pointer of `e` its format, from its `spec` where there is one, the declarations that
/// hold for it, and the symbol in its `manifest`. A name finds its pointer, so the order in a file
/// does not matter. Where two differ in the sign alone, the first one's stands.
///
/// # Errors
/// A witness that types some pointers and not all, or one that the build does not take: it is then
/// of another build. Two that do not agree. A format that the table has no word for.
pub fn typed(
    e: &mut BuildEntry,
    manifest: &[u8],
    spec: Option<&str>,
    declared: &[&Declaration],
) -> Result<(), String> {
    let stated = spec.map(in_spec).transpose()?.unwrap_or_default();
    let mut all = vec![];
    if !stated.is_empty() {
        let says = stated
            .iter()
            .map(|(name, word)| Ok((name.clone(), known(name, word)?)));
        all.push(Witness {
            by: "its spec".into(),
            says: says.collect::<Result<_, String>>()?,
        });
    }
    for d in declared {
        let format = |(name, word): &(String, Option<String>)| {
            Ok((
                name.clone(),
                word.as_deref()
                    .map(|word| known(name, word))
                    .transpose()?
                    .flatten(),
            ))
        };
        let by = format!("{} of {}", d.file, d.entry);
        all.push(Witness {
            by,
            says: d
                .pointers
                .iter()
                .map(format)
                .collect::<Result<_, String>>()?,
        });
    }
    all.extend(in_symbol(e, manifest)?);
    for w in &all {
        of_this_build(e, w)?;
    }
    for p in e.params.iter_mut().filter(|p| p.kind == UNTYPED) {
        let mut says = all.iter().filter_map(|w| {
            let (_, format) = w.says.iter().find(|(name, _)| *name == p.name)?;
            Some((&w.by, (*format)?))
        });
        let Some((first, format)) = says.next() else {
            continue;
        };
        if let Some((other, not)) = says.find(|(_, f)| !agree(format, f)) {
            return Err(format!(
                "{}: `{format}` by {first}, `{not}` by {other}",
                p.name
            ));
        }
        p.kind = format!("PtrTo({format})");
    }
    if e.params.iter().any(|p: &Param| p.kind == UNTYPED) {
        e.shown.push("what its pointers are to".into());
    }
    Ok(())
}

#[cfg(test)]
#[path = "elements_tests.rs"]
mod tests;
