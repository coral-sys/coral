"""Makes the ASKING step of a whole step of DeepSeek-V2-Lite over a dealt pool: the served text word for word, the same arguments and the same results first, and behind them values that every chip makes for itself, bit for bit, so that whoever runs it can compare the chips' copies.

    asking.py STEP OUT [LAYER ..]      layers 0, 13 and 26 where none is named

STEP is a step folder of one whole step (`coral-step/1`, coral/tests/plans/support/mesh_step.rs); OUT, a new folder, gets the like of it. The arrays that are new there are `made`, of 16-bit words, a row a step row:
- `asked.L<n>.hidden`, the row in front of layer n, 2,048 numbers;
- `asked.L<n>.latent`, 512, and `asked.L<n>.turned_key`, 64, as the step stores them;
- `asked.L<n>.queries`, 16 x 192, the last 64 of each head turned;
- `asked.final_norm`, 2,048, what the head reads.

Each value is found by what the text does with it, step by step, and the text is refused where it does anything else. **It is another program than the served one:** libtpu may join, order or round otherwise once such a value is a result. So equal copies here do not show that the served program's are."""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

HIDDEN, LATENT, ROPE, HEADS, HEAD, VOCAB = 2048, 512, 64, 16, 192, 12800
CHIPS = 8
LINE = re.compile(r'  (%\w+)(?::\d+)? = "(?:stablehlo\.)?([\w.]+)"\(([^)]*)\)')


class Text:
    """The operations of `@main`, by the names of what they give."""

    def __init__(self, text):
        self.text = text
        self.begin = text.index("func.func public @main(")
        self.end = text.index('  "func.return"(', self.begin)
        self.ops, self.order = {}, []
        lines, at = text[self.begin : self.end].splitlines(), 0
        while at < len(lines):
            m = LINE.match(lines[at])
            if m:
                whole = lines[at]
                if whole.endswith("({"):  # an operation with a region ends where that closes
                    while not lines[at].startswith("  })"):
                        at += 1
                    whole = lines[at]
                self.ops[m[1]] = (m[2], m[3].split(", ") if m[3] else [], whole.rsplit(" -> ", 1)[1].strip("()"))
                self.order.append(m[1])
            at += 1

    def made_by(self, value, op, type_=None):
        """What `value` is made of, which has to be by `op`."""
        name, operands, own = self.ops.get(value, ("an argument", [], ""))
        if name != op or type_ is not None and own != type_:
            raise SystemExit(f"{value} is made by {name} as {own}, and not by {op} as {type_ or 'anything'}: the text is not one that this program knows")
        return operands

    def one(self, among, what, holds):
        found = [v for v in among if holds(*self.ops[v])]
        if len(found) != 1:
            raise SystemExit(f"{what}: {len(found)} in the text, and not one")
        return found[0]

    def type_of(self, value):
        name, _, nth = value.partition("#")
        if name in self.ops:
            return self.ops[name][2].split(", ")[int(nth or 0)]
        return re.search(re.escape(value) + r": (tensor<[^>]*>)", self.text[self.begin :])[1]


def values(t, layers):
    """The asked values of a text: each one's name and value, and how many layers there are."""
    stores = [v for v in t.order if t.ops[v][0] == "scatter" and t.ops[v][2].endswith(f"x2x{LATENT + 2 * ROPE}xui16>")]
    rows = int(re.match(r"tensor<(\d+)x", t.type_of(t.ops[stores[0]][1][1]))[1])
    of = lambda *n, e="bf16": f"tensor<{'x'.join(map(str, (rows, *n)))}x{e}>"  # noqa: E731
    cuts = [-1, *(t.order.index(s) for s in stores)]
    asked = []
    for n in layers:
        own = t.order[cuts[n] + 1 : cuts[n + 1] + 1]
        cell = t.one(own, f"what layer {n} stores", lambda op, x, _: op == "concatenate" and [t.type_of(v) for v in x[:2]] == [of(LATENT, e="ui16"), of(ROPE, e="ui16")])
        latent, key = t.ops[cell][1][:2]
        queries = t.one(own, f"the turned queries of layer {n}", lambda op, _, own: op == "reshape" and own == of(HEADS * HEAD))
        product = t.one(own, f"the queries' product of layer {n}", lambda op, x, _: op == "dot_general" and t.type_of(x[1]) == f"tensor<{HEADS * HEAD}x{HIDDEN}xbf16>")
        # The norm in front of it: x / sqrt(mean(x^2) + eps) * w, rounded.
        x = t.made_by(t.ops[product][1][0], "convert", of(HIDDEN))[0]
        x = t.made_by(t.made_by(x, "multiply")[0], "multiply")[0]
        hidden = t.made_by(x, "convert", of(HIDDEN, e="f32"))[0]
        asked += [(f"L{n}.hidden", hidden), (f"L{n}.latent", latent), (f"L{n}.turned_key", key), (f"L{n}.queries", queries)]
    heads = [v for v in t.order if t.ops[v][0] == "dot_general" and t.type_of(t.ops[v][1][1]) == f"tensor<{VOCAB}x{HIDDEN}xbf16>"]
    if heads:
        asked.append(("final_norm", t.ops[t.one(heads, "the head's product", lambda *_: True)][1][0]))
    else:  # The head of a step with prompts is a program of its own, and the row is the step's result.
        left = re.match(r'  "func\.return"\(([^)]*)\)', t.text[t.end :])[1].split(", ")
        asked.append(("final_norm", t.one([v for v in left if v in t.ops], "the row that the step leaves", lambda op, x, own: own in (of(HIDDEN), of(HIDDEN, e="ui16")))))
    widths = {"hidden": HIDDEN, "latent": LATENT, "turned_key": ROPE, "queries": HEADS * HEAD, "final_norm": HIDDEN}
    for name, v in asked:
        width = widths[name.split(".")[-1]]
        if t.type_of(v) not in (of(width), of(width, e="ui16")):
            raise SystemExit(f"{name} is {t.type_of(v)}")
    return asked, len(stores), rows


def asking(text, layers):
    """The text with the asked values behind its results; and of each its name and its width."""
    t = Text(text)
    asked, count, rows = values(t, layers)
    if any(n >= count for n in layers):
        raise SystemExit(f"{count} layers")
    bits, kinds, back = [], [], []
    for i, (_, v) in enumerate(asked):
        kind = t.type_of(v)
        whole = kind.replace("xbf16>", "xui16>")
        if whole != kind:
            bits.append(f'  %asked{i} = "stablehlo.bitcast_convert"({v}) : ({kind}) -> {whole}\n')
            v = f"%asked{i}"
        kinds.append(whole)
        back.append(v)
    head, module = text[: t.begin], text[t.begin :]
    close = module.index(") {\n", module.index(") -> ("))
    module = module[:close] + "".join(f", {k}" for k in kinds) + module[close:]
    m = re.search(r'  "func\.return"\((.*?)\) : \((.*?)\) -> \(\)\n', module)
    line = f'  "func.return"({m[1]}, {", ".join(back)}) : ({m[2]}, {", ".join(kinds)}) -> ()\n'
    module = module[: m.start()] + "".join(bits) + line + module[m.end() :]
    # The head says each chip's array.
    slots = [int(n) for n in re.findall(r"^// (?:takes|gives) slot (\d+) ", head, re.M)]
    said, slot = "", max(slots) + 1
    for kind in kinds:
        shape = ", ".join(re.findall(r"(\d+)x", kind))
        for chip in range(CHIPS):
            said += f"// gives slot {slot} ui16 [{shape}] on {chip}\n"
            slot += 1
    head = head.replace("// end of head\n", said + "// end of head\n")
    names = [(f"asked.{name}", [int(n) for n in re.findall(r"(\d+)x", kind)]) for (name, _), kind in zip(asked, kinds)]
    return head + module, names


def main():
    step, out = Path(sys.argv[1]), Path(sys.argv[2])
    layers = [int(n) for n in sys.argv[3:]] or [0, 13, 26]
    said = json.loads((step / "step.json").read_text())
    launch = max(said["launches"], key=lambda l: len(l["args"]))
    old = launch["text"]
    text, names = asking((step / "texts" / f"{old}.mlir").read_text(), layers)
    digest = hashlib.sha256(text.encode()).hexdigest()
    shutil.copytree(step, out)
    (out / "texts" / f"{old}.mlir").unlink()
    (out / "texts" / f"{digest}.mlir").write_text(text)
    launch["text"] = digest
    for name, shape in names:
        launch["results"].append({"array": len(said["arrays"]), "in_place": None, "param": name})
        said["arrays"].append({"cut": None, "dtype": "ui16", "from": "made", "name": name, "shape": shape})
    (out / "step.json").write_text(json.dumps(said, indent=1) + "\n")
    print(f"{old} asks as {digest}: {len(names)} values a chip more, {', '.join(f'{n} {s}' for n, s in names)}")


if __name__ == "__main__":
    main()
