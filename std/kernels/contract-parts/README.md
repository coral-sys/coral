# coral-kernel-contract-parts

## Role
What kernels compute, written once for every device. A part is the value and the footprint of one operation over buffers it
names; a device crate's contract binds a binary's parameters to those buffers and calls the part.

## Trust
Plain Rust, no proof, `#![forbid(unsafe_code)]`. It is trusted (assumption `kernel-declarations`): a wrong part is a wrong declaration of each kernel
that has it, and no start of a server finds it.

The device crates share it, and those of one device may not depend on those of another, so it is a crate of its own. It uses
plain data (`plan/schema`), the attributes (`coral-kernel-contract-forms`) and the proved
words that `#[part]` calls (`plan/contract-builders`), and no device or model
(`config/layers/476-std-kernels-contract-parts.toml`).

## Entry points
One module a kind of operation, such as `row`, `product` or `paged`; `src/lib.rs` lists them, and the first line of each says
what it computes. Beside them stand `facts`, what several of them say of index words, `bits`, the word of a fraction, and
`need`, what the catalogs of both devices ask of a plan's need. `paged` also holds `PagedKv`, the shape of a pool.

## Controls
`tests/parts_called.rs` asks that a contract of some card has each part, itself or through another. `tests/slots_by_name.rs` asks that a contract hands a shared list of slots each buffer under the name that the list has for it.

`tests/planted/<card>/<group>/<name>.faults.txt` holds planted faults of the contract in that file of the card: in its text, in a part or in a
table. `tests/planted-texts` asks that each is refused by its own words. A new text brings its own file.

What stands behind `on:` in a text is a label for its reader: nothing reads it. Which rows a plan can get, the card's lists say (`src/catalog/`).
