//! The contract's token writer (`contract_tokens`) and the fact that equal contract trees denote
//! the same contract (`lemma_contract_den`).
use super::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The contract
/// The tokens of a contract's tree: one forward pass, linear in the contract's size. The buffers
/// that the contract names are those of its `Idx(K_BUFFER, b)` leaves.
pub fn contract_tokens(c: &ContractData) -> (r: Vec<Tok>)
    ensures
        r@ == enc(tree_contract(*c)),
{
    let mut out: Vec<Tok> = Vec::new();
    let ghost start = out@;
    put_open(&mut out);
    proof {
        lemma_open(start, out@);
    }
    let ghost acc0 = Seq::<KeyTree>::empty();
    let ghost b0 = out@;
    put_events(&mut out, &c.events);
    proof {
        lemma_push_step(start, acc0, trees_event(c.events@), b0, out@);
    }
    let ghost acc1 = acc0.push(trees_event(c.events@));
    let ghost b1 = out@;
    put_affine(&mut out, &c.items);
    proof {
        lemma_push_step(start, acc1, tree_affine(c.items), b1, out@);
    }
    let ghost acc2 = acc1.push(tree_affine(c.items));
    let ghost b2 = out@;
    put_ports(&mut out, &c.inputs);
    proof {
        lemma_push_step(start, acc2, trees_port(c.inputs@), b2, out@);
    }
    let ghost acc3 = acc2.push(trees_port(c.inputs@));
    let ghost b3 = out@;
    put_bodies(&mut out, &c.body);
    proof {
        lemma_push_step(start, acc3, trees_body(c.body@), b3, out@);
    }
    let ghost acc4 = acc3.push(trees_body(c.body@));
    let ghost b4 = out@;
    put_outputs(&mut out, &c.outputs);
    proof {
        lemma_push_step(start, acc4, trees_output(c.outputs@), b4, out@);
    }
    let ghost acc5 = acc4.push(trees_output(c.outputs@));
    put_close(&mut out);
    proof {
        lemma_node_bytes(start, acc5, enc_from(acc5, 0));
        assert(acc5 =~= seq![
            trees_event(c.events@),
            tree_affine(c.items),
            trees_port(c.inputs@),
            trees_body(c.body@),
            trees_output(c.outputs@),
        ]);
        assert(start == Seq::<Tok>::empty());
        assert(out@ =~= enc(KeyTree::Node(acc5)));
    }
    out
}

/// Equal contract trees denote the same contract.
pub proof fn lemma_contract_den(a: ContractData, b: ContractData)
    requires
        tree_contract(a) == tree_contract(b),
    ensures
        a.den() == b.den(),
{
    reveal(ContractData::den);
    let sa = seq![
        trees_event(a.events@),
        tree_affine(a.items),
        trees_port(a.inputs@),
        trees_body(a.body@),
        trees_output(a.outputs@),
    ];
    let sb = seq![
        trees_event(b.events@),
        tree_affine(b.items),
        trees_port(b.inputs@),
        trees_body(b.body@),
        trees_output(b.outputs@),
    ];
    assert(sa[0] == sb[0] && sa[1] == sb[1] && sa[2] == sb[2] && sa[3] == sb[3] && sa[4] == sb[4]);
    lemma_events(a.events@, b.events@);
    assert(a.events@.map_values(|e: EventData| e.den()) =~= b.events@.map_values(
        |e: EventData| e.den(),
    ));
    lemma_affine_den(a.items, b.items);
    lemma_ports(a.inputs@, b.inputs@);
    assert(a.inputs@.map_values(|p: PortData| p.den()) =~= b.inputs@.map_values(
        |p: PortData| p.den(),
    ));
    lemma_bodies(a.body@, b.body@);
    assert(a.body@.map_values(|x: BodyNodeData| x.den()) =~= b.body@.map_values(
        |x: BodyNodeData| x.den(),
    ));
    lemma_outputs(a.outputs@, b.outputs@);
    assert(a.outputs@.map_values(|o: OutputData| o.den()) =~= b.outputs@.map_values(
        |o: OutputData| o.den(),
    ));
}

} // verus!
