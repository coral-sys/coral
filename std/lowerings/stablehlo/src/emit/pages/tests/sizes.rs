//! How much memory the programs take at the sizes of a server.
use super::*;
use crate::ir::Operation;

/// The most bytes that the values of a module take at once, its inputs aside, if its operations run
/// in their order and none is fused with another. The same bytes under another shape or type take
/// no room again, nor does an array whose rows are replaced.
fn most_at_once(m: &Module) -> u64 {
    let mut root: Vec<usize> = (0..m.inputs.len()).collect();
    let mut last = root.clone();
    let mut size = vec![0; root.len()];
    for (at, s) in m.steps.iter().enumerate() {
        for v in &s.operands {
            last[root[v.0 as usize]] = at;
        }
        let same = matches!(
            s.op,
            Operation::Reshape
                | Operation::BitcastConvert
                | Operation::PutRows
                | Operation::PutRowsAllDiffer
        );
        for t in &s.results {
            let own = root.len();
            root.push(if same {
                root[s.operands[0].0 as usize]
            } else {
                own
            });
            last.push(at);
            size.push(count(&t.shape).expect("small") * t.element.bytes());
        }
    }
    for v in &m.outputs {
        last[root[v.0 as usize]] = m.steps.len();
    }
    let mut made = m.inputs.len();
    let mut most = 0;
    for (at, s) in m.steps.iter().enumerate() {
        made += s.results.len();
        let held = (m.inputs.len()..made).filter(|v| root[*v] == *v && last[*v] >= at);
        most = most.max(held.map(|v| size[v]).sum());
    }
    most
}

/// What a large program does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Does {
    Keep,
    Attend,
    Both,
}

/// One chip's part of Llama 3.1 8B on eight: 4 heads of 128 over 1, pages of 128. The texts go
/// beside the cases, for a compiler to say what it makes of them.
#[test]
fn the_large_steps_stay_below_a_gigabyte() {
    use Does::{Attend, Both, Keep};
    let number = Element::Bf16;
    let (requests, listed, pages, chips) = (32, 64, 2048, 8);
    for (rows, does) in [
        (32, Keep),
        (512, Keep),
        (32, Attend),
        (512, Attend),
        (32, Both),
        (512, Both),
    ] {
        let new = if does == Keep { kept(number) } else { number };
        let row = array(new, &[rows, 128]);
        let given = [
            array(kept(number), &[pages, 128, 2, 1, 128]),
            array(number, &[rows, 512]),
            array(Element::I32, &[requests, listed]),
            array(Element::I32, &[requests]),
            array(Element::I32, &[requests + 1]),
            array(Element::I64, &[rows]),
            row.clone(),
            row,
        ];
        let words = [1, 4, 1, 128, 1, 0, 0, 0];
        let none = crate::calls::plain();
        let m = match does {
            Keep => {
                let own = [&given[..1], &given[5..]].concat();
                module_on(chips, &own, true, |b| {
                    Ok(vec![keep(b, Val(0), Val(1), (Val(2), Val(3)), false)?])
                })
            }
            Attend => module_on(chips, &given[..5], false, |b| {
                Ok(vec![attend(b, &words, Val(1), OVER, &none)?.0])
            }),
            Both => module_on(chips, &given, true, |b| {
                let (out, pool) = keep_and_attend(b, &words, Val(1), NEW, OVER, &none)?;
                Ok(vec![pool, out])
            }),
        }
        .expect("fits");
        let pool_cast = |s: &crate::ir::Instruction| {
            s.op == Operation::BitcastConvert && s.results[0].shape.first() == Some(&pages)
        };
        assert!(!m.steps.iter().any(pool_cast), "a second copy of the pool");
        let most = most_at_once(&m);
        assert!(most < 1 << 30, "{number:?}, {rows} rows: {most} bytes");
        if let Some(folder) = std::env::var_os("CORAL_HLO_CASES") {
            let name = format!(
                "size-{does:?}-{number:?}-r{rows}-q{requests}-m{listed}-p{pages}-on-{chips}"
            );
            let folder = std::path::Path::new(&folder).join(name);
            std::fs::create_dir_all(&folder).expect("the folder");
            std::fs::write(folder.join("module.mlir"), m.text()).expect("the module");
        }
    }
}
