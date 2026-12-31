//! **What the pointers in a struct are to** ([`in_structs`]), for a kernel that takes its arguments
//! as one struct. The compiler says it: beside a build's field table stands
//! `structs/<entry>.elements`, which `tools/kbuild/cuda_rebuild.py` writes from the type that the
//! pinned compiler gives each member. One line for each pointer of the table:
//! `element params 104 bf16 mainloop.ptr_K`.
//!
//! `null` is a member of type `std::nullptr_t`, where the build left something out: no buffer goes
//! there. `none` is a live pointer whose type says no format, a `void *`: it stays untyped, and the
//! build is named for it.
use super::elements::{format_of, UNTYPED};
use super::{field_name, BuildEntry, Param};

/// Gives each pointer in a struct of `e` its kind, by the lines of `elements`. Without that file
/// they stay untyped.
///
/// # Errors
/// A line of another form, a word that the table does not have, a line that is of no pointer of the
/// structs or is there twice, and a pointer without a line: the file is then of another build.
pub fn in_structs(e: &mut BuildEntry, elements: Option<&str>) -> Result<(), String> {
    let Some(elements) = elements else {
        return Ok(());
    };
    let structs: Vec<(usize, String)> = e
        .structs
        .iter()
        .map(|s| (s.param, s.name.clone()))
        .collect();
    let is_in = |p: &Param| {
        structs
            .iter()
            .any(|(at, _)| Some(*at) == p.field.map(|f| f.0))
    };
    let mut open: Vec<&mut Param> = e
        .params
        .iter_mut()
        .filter(|p| p.kind == UNTYPED && is_in(p))
        .collect();
    for line in elements.lines().filter(|l| !l.starts_with('#')) {
        let ["element", of, byte, word, path] = line.split(' ').collect::<Vec<_>>()[..] else {
            return Err(format!("its elements: cannot read `{line}`"));
        };
        let name = field_name(of, path);
        let at = open.iter().position(|p| {
            let (param, first) = p.field.unwrap_or_default();
            let named = structs
                .iter()
                .any(|(at, struct_)| *at == param && struct_ == of);
            named && p.name == name && first.to_string() == byte
        });
        let p = open.remove(at.ok_or(format!(
            "its elements: `{line}` is of no pointer that is left in a struct"
        ))?);
        p.kind = match (word, format_of(word)) {
            ("null", _) => "NullPtr".into(),
            ("none", _) => UNTYPED.into(),
            (_, Some(format)) => format!("PtrTo({format})"),
            (_, None) => return Err(format!("{name}: the table has no format `{word}`")),
        };
    }
    match &open[..] {
        [] => Ok(()),
        [p, ..] => Err(format!(
            "{}: its elements have no line of this pointer",
            p.name
        )),
    }
}

#[cfg(test)]
#[path = "struct_elements_tests.rs"]
mod tests;
