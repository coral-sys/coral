# coral-driver-pjrt

## Role
Bindings of the PJRT C API, by which a device's plugin takes compiled programs. `src/api.rs`: the plugin's table of functions, version 0.120 of the header, and how one of them
is called; `src/api/layout-0.120.txt` is what a C compiler says of the header and of its layouts extension, and the tests hold every struct to it. `src/client.rs`: open the plugin and its client, list the devices, load or compile a
program, close. `src/exec.rs`: buffers, executions, events, read-backs. `src/layouts.rs`: how the plugin lays out a program's arrays and one from the host, by its layouts extension. One function makes one call of the plugin.
`src/library.rs`: the trait `PluginCalls`, which says what each call promises, and `Pjrt`, which makes them.

## Trust
Trusted, every file of it. `unsafe` stands in it for the calls of the plugin and of the system's loader, for memory that the plugin names or gives back, for sending its objects to another thread, and for putting back what the process does at four signals (`src/client/signals.rs`). Host memory that the plugin may still read or write is never freed: `src/exec.rs` lets it go by the plugin's own event,
and keeps it for the process where the plugin does not say. Tested on a plugin made in the tests.

**Opening the plugin takes the process's variables away, for good,** but those of a short list (`src/client/surroundings.rs`), and refuses a process with more than one thread. A program reads its own variables before it. Variables that other parts of the program, or crates that it uses, read later are gone too: what a server needs of them it has to read before.

The promises in `src/library.rs` are believed. Beside each stands what it rests on: the header, a measurement, or nothing yet. No code of this repository is proved over them yet, and no server uses the crate. The premises and their evidence are in `trust/assumptions/std/drivers/pjrt.md`.

## Entry points
`library::PluginCalls`, `library::Pjrt`, `folder::ServersFolder`, `client::Plugin::open_plugin`.
