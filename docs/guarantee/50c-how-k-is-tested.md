**No kernel has to be tested before it is served.** No build, no check of CI and no start of a server asks for a run of a kernel on a card, and
no part of [what is claimed](05-what-is-claimed.md) rests on one. That each kernel keeps to the bytes of its declaration, leaves the integer facts that it states and copies exactly, at every size that the declaration allows, is
hypothesis K ([section 5.2](50-trust.md)). That its results are acceptable is expected for ordinary numbers, and is no part of K ([wrong numbers](05i-wrong-numbers.md)). That the declaration is right is trusted (assumption `kernel-declarations`).

**What a test can do.** It can show that a kernel, or its declaration, is wrong: at the sizes, the inputs and on the card of that run. If it finds nothing, it says nothing of
another size, another input or another card. So a passed run is a reason to believe K, and never a part of the proof.

**The tools**, for whoever suspects a kernel:

- `tests/fake-driver/tests/graph_order` takes real steps of a served target on a card and keeps what each launch was given. It
  replays them, as the captured graph and one launch at a time, and compares every byte with a value. It can plant faults, such as an old pointer kept in a graph, to show that it would see one.
- The same program asks one kernel in its place in such a step: whether it keeps to its memory, whether changed neighbours change a row's bytes, and whether its results lie within the rule below.
- `tools/coral-oracle` calculates an operation's exact result and holds the one rule for how far a result that rounds may lie from it
  (`tools/coral-oracle/src/policy/mod.rs`; in words in [wrong numbers](05i-wrong-numbers.md)). A copy has to be exact, and a choice one that the operation accepts.

**What is asked of a whole model** is another matter: how near the scores of a served model come to a reference, and whether it passed, is on its target's page.

**What no such run sees**, whatever it asks: a write outside the contract's bytes that puts back what was there, and a read outside them that changes no output; a kernel that is wrong
only at a size, a place in a long window or a number that was not tried; and which declarations nobody has held against a card.
