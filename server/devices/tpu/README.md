# coral-server-device-tpu

## Role
What every application on eight TPU chips of one kind takes of the card, as the one value `card` that the shared startup reads. It names no model.

Where to start: `src/lib.rs`, `card`. `src/mesh.rs` finds the chips in Linux's list of PCI devices, and refuses any number but eight. `src/session.rs` opens by the serving root of the application's chips (`MeshKind`; `engines/shared/tpu`), which names what opens the chips.

| Option of a start | What is read | Held by |
| --- | --- | --- |
| `--kernels DIR` | the manifest of each program: the SHA-256 of its text and of its compiled file | a pin |
| `--objects DIR` | the text of each program that the plans launch | the manifests |
| `--programs DIR` | the compiled files | the manifests |
| `--libtpu DIR` | the driver library | a pin |

No page is copied to the host's memory here: a start with `--host-cache-pages` is refused by that name (`src/session.rs`).

## Trust
Plain Rust, no proof. It holds no pin and no device; the verified startup checks what it is given.

## Entry points
`card`, `MeshKind`, `NOT_MEASURED`, `PinsPrograms`
