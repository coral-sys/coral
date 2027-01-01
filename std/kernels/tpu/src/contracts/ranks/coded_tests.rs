use super::all_products_in_codes;
use coral_plan_schema::contract_data::{OperandWire, ViewWire};
use coral_plan_schema::declared::DeclaredWire;

fn made(rows: i64) -> DeclaredWire {
    all_products_in_codes::said(0, &[rows]).unwrap_or_else(|e| panic!("{rows} rows: {e:?}"))
}

/// The name of the array that cell `c` of `v` lies in.
fn array(d: &DeclaredWire, v: &ViewWire, c: usize) -> &'static str {
    d.buffers[v.cells[c].buffer.0 as usize].name
}

/// What stands wrong in a contract of `k` chips' products, if anything: of each chip one node,
/// whose operands are the chip's own row, one number a cell, and its own weight, a number of two
/// cells: a byte of its codes and then a 32-bit scale of its own scales.
fn wrong(d: &DeclaredWire) -> Option<String> {
    if (d.contract.body.len(), d.contract.outputs.len()) != (8, 8) {
        return Some(format!("{} nodes", d.contract.body.len()));
    }
    for (k, node) in d.contract.body.iter().enumerate() {
        let ports: Vec<_> = node
            .args
            .iter()
            .map(|a| match a {
                OperandWire::Input(p) => &d.contract.inputs[*p as usize].view,
                other => panic!("chip {k}: {other:?}"),
            })
            .collect();
        let [x, w] = ports[..] else {
            return Some(format!("chip {k}: {} operands", ports.len()));
        };
        let cells = |v: &ViewWire| -> Vec<(&'static str, u64)> {
            let of = |c: usize| (array(d, v, c), v.cells[c].width);
            (0..v.cells.len()).map(of).collect()
        };
        let own = |n: &str| format!("{n}{k}");
        let (row, weight) = (cells(x), cells(w));
        if row.len() != 1 || row[0].0 != own("x") || row[0].1 != 2 {
            return Some(format!("chip {k}: its row is {row:?}"));
        }
        let named = weight.len() == 2 && weight[0].0 == own("w") && weight[1].0 == own("scale");
        if !named || (weight[0].1, weight[1].1) != (1, 4) {
            return Some(format!("chip {k}: its weight is {weight:?}"));
        }
        let out = &d.contract.outputs[k].view;
        if array(d, out, 0) != own("y") {
            return Some(format!("chip {k}: it gives {}", array(d, out, 0)));
        }
    }
    None
}

/// Each chip's product is its own node over its own row and its own weight of two cells a number.
/// Planted: two chips' scales exchanged, two chips' codes, and a weight without its scales.
#[test]
fn each_chip_has_a_number_of_a_code_and_a_scale() {
    for rows in [32, 1024] {
        let d = made(rows);
        assert_eq!(wrong(&d), None, "{rows} rows");
        for (what, cell) in [("the scales", 1), ("the codes", 0)] {
            let mut other = d.clone();
            let of = |name: &str| {
                let ports = d.contract.inputs.iter();
                let mut at = ports
                    .enumerate()
                    .filter(|(_, p)| array(&d, &p.view, 0) == name);
                at.next().expect(name).0
            };
            let (two, five) = (of("w2"), of("w5"));
            let buffer = |p: usize| d.contract.inputs[p].view.cells[cell].buffer;
            other.contract.inputs[two].view.cells[cell].buffer = buffer(five);
            other.contract.inputs[five].view.cells[cell].buffer = buffer(two);
            let said = wrong(&other).expect("two chips' arrays exchanged");
            assert!(said.starts_with("chip 2: its weight"), "{what}: {said}");
        }
        let mut bare = d.clone();
        let mut inputs = bare.contract.inputs.iter_mut();
        let w = inputs.find(|p| p.view.cells.len() == 2).expect("a weight");
        w.view.cells.pop();
        assert!(wrong(&bare).is_some_and(|s| s.starts_with("chip 0: its weight")));
    }
}
