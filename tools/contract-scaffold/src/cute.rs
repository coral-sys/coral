//! **What a CuTe build was compiled for** ([`compiled`]). CuTe is a Python library: a call with
//! tensors compiles the kernel, and what the call says is folded into the code. No launch can say
//! another width or another bias, so a contract has to answer for them.
//!
//! The call stands in the build's spec, `specs/<entry>.json`, by which
//! `tools/kbuild/cuda_rebuild.py` makes it. The object's symbol spells each tensor too:
//! `tensorptrbf16gmemalign128oi64204820481` is rows of 2,048 bf16, one after another, at a multiple
//! of 128 bytes. The two must agree. The bias stands in the call alone.
use super::{elements::UNTYPED, text, BuildEntry};
use coral_kernel_manifest::{parse_manifest, CodeForm};
use serde_json::Value;
use std::collections::BTreeMap;

/// A format of a call that says itself how it is read: the call's word, and the table's.
const WORDS: [(&str, &str); 4] = [
    ("bfloat16", "bf16"),
    ("float32", "f32"),
    ("int32", "i32"),
    ("int64", "i64"),
];
/// Behind a format of one byte: the call has four such numbers in each f32, for the build's worker
/// makes no tensor of bytes.
const FOUR_IN_ONE: &str = " in f32";

/// **What a call says that brings its own lines**, `says` of its spec, written by hand beside the
/// kernel:
/// - `args`: a name for each thing that the call gives by its place, of a tensor the kernel's own
///   name for it. The others have the call's word;
/// - `named`: the kernel's own name for a tensor whose word in the call is another;
/// - `tensors`: for each tensor of the call its format and a name for each of its sizes,
///   `["bf16", "rows", "heads"]`. A name stands for one number wherever it is; a size without one
///   is not read;
/// - `own`: the pointers of the kernel that are no tensor of the call, with their formats: room
///   that FlashInfer takes itself;
/// - `numbers`: the call's other words, which are numbers of the launch or stand in the manifest;
/// - `fixed`: those of its words that such a build has to say as they stand there, `null` too;
/// - `folded`: those of its words that are whole numbers in the build's code;
/// - `chosen`: a constant that the source takes by a size, `["rows", 512, 1, 4]`: 1 where there are
///   fewer than 512 rows, else 4;
/// - `block`: a constant that follows from the block's threads, `{"name": "rows_per_block",
///   "threads": 32, "of": "H", "bytes": 2, "more": 4}`: one for each 32 threads, each of which
///   takes 2 bytes of shared memory for each of `H` and 4 more. The build's shared memory has to be
///   that of them all;
/// - `symbol` and `entry`: what the object's symbol has in it, and the entry's name, with the names
///   above in braces. `{module}` and `{class}` are the call's, without dots, and `{mX.align}` is
///   the multiple at which the kernel wants `mX`;
/// - `consts`: those of the names that a contract answers for. `SHARED` is the build's number of
///   shared bytes, and a tensor's name is 1: the call gives it.
fn said_compiled(
    e: &mut BuildEntry,
    symbol: &str,
    (threads, shared): (u64, u64),
    spec: &Value,
) -> Result<(), String> {
    let (says, call) = (&spec["says"], &spec["kwargs"]);
    let all = |word: &str| {
        let lines = says[word].as_object().map(|m| m.iter());
        lines.ok_or(format!("its `says` has no `{word}`"))
    };
    let list = |v: &Value| -> Vec<String> {
        let words = v.as_array().into_iter().flatten();
        words.filter_map(|w| w.as_str().map(String::from)).collect()
    };
    let (mut known, mut formats) = (BTreeMap::new(), BTreeMap::new());
    let (places, args) = (list(&says["args"]), spec["args"].as_array());
    let (numbers, folded) = (list(&says["numbers"]), list(&says["folded"]));
    let given = args.map_or(0, Vec::len);
    if given != places.len() {
        return Err(format!(
            "its call gives {given} tensors by their place, and its `says` names {places:?}"
        ));
    }
    let read = |(at, name): &(usize, &String)| {
        !says["tensors"][*name].is_null() || numbers.contains(name) && spec["args"][*at].is_number()
    };
    if let Some((_, name)) = places.iter().enumerate().find(|x| !read(x)) {
        return Err(format!("its `says` has no line for the tensor `{name}`"));
    }
    for (name, line) in all("tensors")? {
        let at = places.iter().position(|place| place == name);
        let said = at.map_or(&call[name], |at| &spec["args"][at]);
        let wrong = || format!("`{name}` of its call, {said}, is not {line}");
        let words = list(line);
        let (format, names) = words.split_first().ok_or_else(wrong)?;
        let (format, held) = match format.strip_suffix(FOUR_IN_ONE) {
            Some(format) => (format, "f32"),
            None => (&format[..], &format[..]),
        };
        let sizes = said["tensor"].as_array().ok_or_else(wrong)?;
        if !WORDS.iter().any(|w| said["dtype"] == w.0 && w.1 == held) || sizes.len() != names.len()
        {
            return Err(wrong());
        }
        for (at, (size, name)) in sizes.iter().zip(names).enumerate() {
            let packed = if at + 1 == sizes.len() && held != format {
                4
            } else {
                1
            };
            let n = size.as_u64().ok_or_else(wrong)? * packed;
            if !name.is_empty() && *known.entry(name.clone()).or_insert(n) != n {
                return Err(wrong());
            }
        }
        let own = says["named"][name].as_str().unwrap_or(name);
        formats.insert(format!("{own}.ptr"), format.to_string());
    }
    for (name, format) in says["own"].as_object().into_iter().flatten() {
        let format = format.as_str().unwrap_or_default();
        if formats
            .insert(format!("{name}.ptr"), format.to_string())
            .is_some()
        {
            return Err(format!("`{name}` is a tensor of its call too"));
        }
    }
    for (word, line) in says["fixed"].as_object().into_iter().flatten() {
        let said = call.get(word);
        let said = said.ok_or(format!("its call says no `{word}`"))?;
        if said != line {
            return Err(format!(
                "its call says `{word}` as {said}, and its own lines as {line}"
            ));
        }
    }
    let mut words = call.as_object().into_iter().flat_map(|all| all.keys());
    if let Some(word) = words.find(|w| {
        !numbers.contains(w)
            && !folded.contains(w)
            && says["fixed"].get(w.as_str()).is_none()
            && !(call[w.as_str()].is_object() && !says["tensors"][w.as_str()].is_null())
    }) {
        return Err(format!(
            "its call says `{word}`, which none of its own lines reads"
        ));
    }
    for name in folded {
        let n = call[&name].as_f64();
        let n = n.filter(|n| n.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(n));
        let n = n.ok_or(format!(
            "`{name}` of its call, {}, is no whole number",
            call[&name]
        ))?;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a whole number of 32 bits, asked above"
        )]
        known.insert(name, n as u64);
    }
    let block = &says["block"];
    if !block.is_null() {
        let of = block["of"].as_str().and_then(|of| known.get(of));
        let number = |word: &str| block[word].as_u64();
        let (Some(name), Some(each), Some(of), Some(bytes), Some(more)) = (
            block["name"].as_str(),
            number("threads").filter(|n| *n > 0),
            of,
            number("bytes"),
            number("more"),
        ) else {
            return Err(format!("its `block`, {block}, does not read"));
        };
        let (n, need) = (threads / each, threads / each * (bytes * of + more));
        if n == 0 || threads % each != 0 || shared != need {
            return Err(format!(
                "{shared} shared bytes, and a block of {threads} threads with {n} {name} takes {need}"
            ));
        }
        known.insert(name.to_string(), n);
    }
    for (name, line) in says["chosen"].as_object().into_iter().flatten() {
        let of = line[0].as_str().and_then(|of| known.get(of));
        let (Some(of), Some(under), Some(few), Some(many)) =
            (of, line[1].as_u64(), line[2].as_u64(), line[3].as_u64())
        else {
            return Err(format!("`{name}` is chosen by {line}, which does not read"));
        };
        let n = if *of < under { few } else { many };
        known.insert(name.clone(), n);
    }
    let aligned: Vec<_> = (e.params.iter())
        .filter_map(|p| Some((p.name.strip_suffix(".ptr")?.to_string(), p.multiple_of)))
        .collect();
    let filled = |word: &str| {
        let mut text = says[word].as_str().unwrap_or_default().to_string();
        for (name, of) in [("{module}", &spec["module"]), ("{class}", &spec["kernel"])] {
            text = text.replace(name, &of.as_str().unwrap_or_default().replace('.', ""));
        }
        for (name, multiple) in &aligned {
            text = text.replace(&format!("{{{name}.align}}"), &multiple.to_string());
        }
        let text = known.iter().fold(text, |text, (name, n)| {
            text.replace(&format!("{{{name}}}"), &n.to_string())
        });
        match text.is_empty() || text.contains('{') {
            true => Err(format!("its `says` has no whole `{word}`: {text:?}")),
            false => Ok(text),
        }
    };
    let (of, entry) = (filled("symbol")?, filled("entry")?);
    if !symbol.contains(&of) {
        return Err(format!("its symbol has no `{of}`"));
    }
    if e.entry != entry {
        return Err(format!("its call is that of {entry}"));
    }
    for p in e
        .params
        .iter_mut()
        .filter(|p| p.kind == UNTYPED && p.field.is_some())
    {
        let format = formats
            .get(&p.name)
            .ok_or(format!("{}: a pointer to no tensor of its call", p.name))?;
        p.kind = format!("PtrTo({format})");
    }
    known.insert("SHARED".to_string(), shared);
    for name in list(&says["consts"]) {
        let given = (!says["tensors"][&name].is_null()).then_some(1);
        let n = known.get(&name).copied().or(given);
        let n = n.ok_or(format!("the constant {name} is no size of its call"))?;
        e.consts.push((name, n));
    }
    Ok(())
}

/// Gives `e` what its call says, where its `spec` is a CuTe build's: by the spec's own lines,
/// `says` ([`said_compiled`]).
///
/// # Errors
/// A kernel that brings no lines. A tensor, a format, a size or a word of the call that is not as
/// the lines say. A symbol that is not of the call, and shared memory that is not that of what a
/// block takes.
pub fn compiled(e: &mut BuildEntry, manifest: &[u8], spec: &str) -> Result<(), String> {
    // Python writes a float over every bound as `Infinity`, for which JSON has no word.
    let spec: Value = serde_json::from_str(&spec.replace(": Infinity", ": null"))
        .map_err(|e| format!("its spec does not parse: {e}"))?;
    if spec["compiler"] != "cutedsl" {
        return Ok(());
    }
    if !spec["says"].is_null() {
        let m = parse_manifest(manifest).map_err(|e| format!("does not parse: {e:?}"))?;
        let CodeForm::Kernel(k) = &m.code else {
            return Err("not a kernel binary".into());
        };
        let block = (u64::from(k.block.x), u64::from(k.shared));
        return said_compiled(e, text(manifest, k.symbol)?, block, &spec);
    }
    Err("a CuTe kernel whose spec has no `says`".into())
}

#[cfg(test)]
#[path = "cute_tests.rs"]
mod tests;
