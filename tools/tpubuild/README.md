# tpubuild

Makes the TPU programs that a server loads, ahead of time and without a chip: Python with the pinned JAX and libtpu. Run it by `env/run.sh -m tpubuild ..`; the tests by `tests/run.sh`. `tests/run.sh` leaves out the modules that follow the pinned kernels and says so; each is a run of its own, `PART_PROCESSES=5 tests/run.sh tests.test_transfers_of_<part>`. Quickest in three runs more: `tests.test_attention`, `_program` and `_texts`; `tests.test_attention_store`, `tests.test_attention_two_heads` and `tests.test_windowed_list`; and all others that `tests/run.sh names` prints.

- `tpubuild build --target v5e-8 --out DIR TEXTS..` compiles StableHLO texts. With `--names LIST` it also writes what a server's start reads: a manifest and a text for each name, and the lists of the program files and of the library. (`tpubuild/compiler.py`, `tpubuild/manifest.py`)
- `tpubuild verify DIR` compares every text and program of a folder with its SHA-256, and what each program's own file says that it takes and gives with the manifest: types, lengths, layouts and the storage that results take over, argument by argument. It needs no chip and no library, and no whole file in memory. A server's folder may have a manifest for each name alone. A file that no manifest names is said, and not read. (`tpubuild/said.py`)
- `python3 -m tpubuild.folder` joins two folders, so that only changed texts are compiled anew.
- `python3 -m tpubuild.same KEPT OTHER` tells whether two builds of the same texts are the same programs. Their bytes never are: each holds its module's running number. (`tpubuild/same.py`)
- `tpubuild.lower` turns each pinned kernel of `kernels/` into one StableHLO function: those that a server takes go to `std/lowerings/stablehlo/calls`, with their digests, the example to `calls/`. `--check` makes them again and compares.

**Served programs are joined (`tpubuild.folder join`), never built into**: no two builds of a text have the same bytes, and evidence names the files.

**What a build refuses**, by name:
- to make a program anew that the folder has already: join, or build into a new folder;
- a kept array that the text casts as a whole, or one of 1 MiB or more that the compiled program copies as a whole. **One copy is let:** a store of whole numbers of at most 16 MiB that is brought whole into the chip's fast memory and back; the manifest names the argument, the bytes and how often. The bits are not in question there, the limit is one of time (`FEW` in `compiler.py`);
  `--stores-stay SHA256` tells libtpu to leave a text's kept arrays in the large memory, chosen by their exact sizes. It moves arrays and changes no number; the manifest names the sizes for each program that had it, and the check for copies judges them as any other. Another array of just such a size stays there too, which is a matter of time;
  **In a loop** (`stablehlo.while`) a kept array is followed through the body, and any copy of it in a turn is refused, also of a small store;
- a program in which another array lies in the fast memory of a pinned kernel while that runs, by libtpu's own plan (`regions.py`), or for whose pinned kernel that plan names no region, or in which not as many calls of pinned kernels are found as the text makes. The plan comes from a second compile, since a program compiled with it holds a folder's name. Before a build the tool plants an array in such a region and has to find it; for v5e this look at the plan's form is shown on a kernel for v6e;
- a program whose own file says another type, length, layout or storage of an argument or a result than its text, by its place; and a file that cannot be read for it. Two arguments that are alike in all of these and exchanged are the same signature: no such check can tell them;
- programs that see one array lie in two ways on the chip, or in another way than the library lays it by default;
- for v6e, a sum of float parts over the chips that the text has in another type than bf16, or that the compiled program does not make whole, in one all-reduce in bf16; and a gather or a scatter that the text does not have. A text named by `--wide-sums` may add in another type: the manifest and the output say how many such sums it has and how many of them are taken apart, and its sums in bf16 have to be whole all the same. Two sums that libtpu joins into one all-reduce count as two whole ones: each still adds all its rows in one step. The largest of the chips' numbers is no sum. This rule is one of time, and of no such form coming back unseen: that a sum has the same bits on every chip is believed in either type (`xla-equal-copies`). Of v5e nothing of this is asked, and the output says so;
- a call outside the pinned kernels, a sharding, another number of replicas than chips, and storage that the program did not take as its text says;
- a name without a text, a text without a name, and a text that its name does not pin.

Not judged: a copy of a pool that a program only reads. The test of each pinned kernel looks for that.

A folder has `manifest.json` (format `coral-programs/1`: each program's digests, arrays, donated storage and memory), `texts/<sha256>.mlir` and `programs/<sha256>.pjrt`.

## What a new pinned kernel needs before a server takes it
- Against its plain twin on the CPU, with a planted fault, and on a chip within a limit that was derived before.
- **Every load, store and wait followed, with real tables** (`tpubuild/transfers.py`): no slot is loaded, stored, read or written while a transfer of it is under way. A race that is won on our chips shows in no run. A kernel that transfers gives the steps itself (`Kernel.steps`): each number of blocks up to one that shows the round repeating, and for the latents that are dealt to the chips each order of short and long blocks. `tpubuild.lower` follows a text that is new or changed before it writes it, and the tests follow all.
- **The same step ten times inside the merged program that is served,** on all its chips, all places live, everything read back: every bit the same, and right. The kernel alone is a second case and no substitute, since a server runs it inside a merged program.
- A planted fault in the same program. That run has to fail there.

## Trust
**That a program came from the text beside it is trusted, not checked.** Two compiles of one text give different bytes, so the hash of a program names a file and says nothing of its text.
A program is bound to the libtpu that made it (`libtpu`, `xla`). Whoever loads a program compares its hash first: not every libtpu refuses a damaged file (0.0.34 loaded one, 0.0.55 did not).
