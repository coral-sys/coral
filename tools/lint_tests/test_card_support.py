"""Lint controls: class CardSupport (run by tools/test_lint.py; shared harness in lint_harness.py). What a card gives its applications (server/devices/mi210, server/devices/h100) stands apart from
every model and from the other card, and the boot that all applications share (server/startup) from every card. The rule own-vendor, which follows a way through other crates, has its
planted faults in tools/test_hygiene.py."""

from __future__ import annotations

from lint_harness import Base, crate_path

BOOT = crate_path("coral-server-startup")
CARDS = {card: crate_path(f"coral-server-device-{card}") for card in ("mi210", "h100")}
OTHER = {"mi210": "h100", "h100": "mi210"}


class CardSupport(Base):
    def refused(self, src: str, dst: str, layer: str) -> None:
        """The edge from the crate at `src` to the one at `dst` is refused by the layer of `src`, which does not list `layer`."""
        self.t.add_dep(src, dst)
        edge = f"`{self.t.package(src)}` -> `{self.t.package(dst)}`"
        errs = [e for e in self.t.strata() if edge in e and f"layer `{src}` may depend on" in e and f"not `{layer}`" in e]
        self.assertEqual(len(errs), 1, "\n".join(self.t.strata()))
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_a_cards_crate_never_uses_a_model(self):
        for card in self.cases(tuple(CARDS)):
            with self.subTest(card=card):
                self.refused(CARDS[card], crate_path("coral-model-llama31"), "std/models")

    def test_a_cards_crate_never_uses_a_planner(self):
        for card in self.cases(tuple(CARDS)):
            with self.subTest(card=card):
                self.refused(CARDS[card], crate_path("coral-planner-lm"), "std/planners")

    def test_a_cards_crate_never_uses_an_application(self):
        for card in self.cases(tuple(CARDS)):
            with self.subTest(card=card):
                app = self.application()
                self.refused(CARDS[card], app, app)

    def test_a_cards_crate_never_uses_the_other_cards(self):
        for card, dst in self.cases([(c, f"coral-{kind}-{OTHER[c]}") for c in CARDS for kind in ("server-device", "kernel")]):
            with self.subTest(card=card, dst=dst):
                self.refused(CARDS[card], crate_path(dst), crate_path(dst))

    def test_the_h100s_crate_links_no_root_of_rounded_operators(self):  # else every application on the card would
        for root in self.cases(("coral-qwen36-h100-fp8-session", "coral-deepseek4-h100-session")):
            with self.subTest(root=root):
                self.refused(CARDS["h100"], crate_path(root), crate_path(root))

    def test_a_cards_crate_never_uses_device_initialization_itself(self):  # its root does
        for card in self.cases(tuple(CARDS)):
            with self.subTest(card=card):
                self.refused(CARDS[card], crate_path(f"coral-device-{card}"), crate_path(f"coral-device-{card}"))

    def test_the_shared_boot_uses_no_card(self):
        for card in self.cases(tuple(CARDS)):
            with self.subTest(card=card):
                part = f"{CARDS[card]}/planted-part"  # in the card's layer: the card's own crate uses the boot, and cargo would refuse the circle first
                self.t.new_crate(part, f"coral-planted-part-{card}")
                self.refused(BOOT, part, CARDS[card])

    def test_the_shared_boot_uses_no_root(self):
        for card in self.cases(tuple(CARDS)):
            with self.subTest(card=card):
                self.refused(BOOT, root := crate_path(f"coral-shared-{card}"), root)

    def test_a_cards_crate_never_uses_the_other_cards_root(self):  # each root of engines/shared has a layer of its own
        for card, other in self.cases((("h100", "mi210"), ("mi210", "h100"))):
            with self.subTest(card=card):
                self.refused(CARDS[card], root := crate_path(f"coral-shared-{other}"), root)

    def test_a_cards_crate_never_names_a_model(self):
        for card in self.cases(tuple(CARDS)):
            with self.subTest(card=card):
                self.t.append(f"{CARDS[card]}/src/lib.rs", 'const PLANTED: &str = "llama";\n')
                self.only_new("model-name", "llama")

    def test_the_shared_boot_never_names_a_vendor(self):
        for word in self.cases(("cuda", "rocm", "h100", "mi210")):
            with self.subTest(word=word):
                self.t.append(f"{BOOT}/src/lib.rs", f'const PLANTED: &str = "{word}";\n')
                self.only_new("vendor-symbols", word)


# What stands on one card, from what its kernels declare up to an application of Llama, by the crates' names.
STACK = {card: (f"coral-kernel-{card}-declarations", f"coral-device-{card}", f"coral-shared-{card}", f"coral-server-device-{card}", f"coral-llama31-{card}") for card in CARDS}
VENDOR = {"mi210": "hip", "h100": "cuda"}


class OneTrustedFunction(Base):
    """What a card's kernels declare is asked by one trusted function, alone in a crate of its own. A second one there, and any at all in the crate that initializes the card, is refused by name."""

    PLANTED = "\nverus! {\n%s#[verifier::external_body]\npub fn planted_raw() {}\n}\n"
    TAG = "// Trust assumption `kernel-declarations`.\n"

    def says(self, rule: str, file: str, *words: str) -> None:
        errs = [e for e in self.t.vla(rules=[rule]) if e.startswith("error[") and f"[{rule}]" in e and file in e]
        self.assertTrue(any(all(w in e for w in words) for e in errs), f"{rule}, {file}:\n" + "\n".join(errs))
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_a_trusted_function_in_a_cards_device_initialization_is_refused(self):
        for card, name, rule in self.cases([(c, f, r) for c in CARDS for f in ("constants.rs", "vendor.rs", "pins.rs", "lib.rs") for r in ("tcb-external-body", "crate-classes")]):
            with self.subTest(card=card, name=name, rule=rule):
                file = crate_path(f"coral-device-{card}", f"src/{name}")
                self.t.append(file, self.PLANTED % self.TAG)
                self.says(rule, file, "external_body")

    def test_a_second_trusted_function_is_refused(self):
        for card, tag, word in self.cases([(c, t, w) for c in CARDS for t, w in (("", "without a `Trust assumption"), (self.TAG, "does not list"))]):
            with self.subTest(card=card, tag=tag):
                file = crate_path(f"coral-kernel-{card}-declarations", "src/lib.rs")
                self.t.append(file, "\n" * 12 + self.PLANTED % tag)  # far from the tag of the one that is there
                self.says("trust-items-one-assumption", file, word)

    def test_a_trusted_function_in_another_file_of_its_crate_is_refused(self):
        for card in self.cases(tuple(CARDS)):
            with self.subTest(card=card):
                file = crate_path(f"coral-kernel-{card}-declarations") + "/src/planted.rs"
                self.t.new_module(file, (self.PLANTED % self.TAG).lstrip())
                self.says("tcb-external-body", file, "external_body")


class OneCard(Base):
    """No crate of a card reaches the other card's kernels, device initialization or driver: by an edge of its own, of any kind (its layer's list), or through another crate (the rules by folder in strata.toml)."""

    def edge(self, src: str, dst: str, section: str = "dependencies") -> None:
        """The edge is refused by the layer of `src`."""
        self.t.add_dep(crate_path(src), crate_path(dst), section)
        errs = [e for e in self.t.strata() if f"`{src}` -> `{dst}`" in e and "may depend on" in e]
        self.assertEqual(len(errs), 1, "\n".join(self.t.strata()))
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_device_initialization_uses_no_other_cards_catalog(self):
        for card, section, src, dst in self.cases([(c, s, src, dst) for c in CARDS for s in ("dependencies", "build-dependencies", "dev-dependencies") for src, dst in ((f"coral-device-{c}", f"coral-kernel-{OTHER[c]}"),
                                                    (f"coral-device-{c}", f"coral-kernel-{OTHER[c]}-declarations"), (f"coral-kernel-{c}-declarations", f"coral-kernel-{OTHER[c]}"))]):
            with self.subTest(section=section, src=src, dst=dst):
                self.edge(src, dst, section)

    def test_what_every_card_shares_uses_no_cards_catalog(self):
        for src, card, section in self.cases([(s, c, k) for s in ("coral-plan-kernel-declarations", "coral-backend-gpu-init", "coral-runtime-root-session") for c in CARDS for k in ("dependencies", "build-dependencies")]):
            with self.subTest(src=src, card=card, section=section):
                self.edge(src, f"coral-kernel-{card}", section)

    def test_no_way_leads_to_the_other_card(self):
        """The shared conversion of declarations is given the right to a card's catalog and uses it: then each crate of the other card is refused by name, and none of that card's own."""
        for card, section in self.cases([(c, s) for c in CARDS for s in ("dependencies", "build-dependencies")]):
            with self.subTest(card=card, section=section):
                shared, catalog = crate_path("coral-plan-kernel-declarations"), f"coral-kernel-{OTHER[card]}"
                self.t.edit("config/layers/474-plan-kernel-declarations.toml", "may_depend_on = [\n", f'may_depend_on = [\n  "{crate_path(catalog)}",\n')
                self.t.add_dep(shared, crate_path(catalog), section)
                errs = self.t.strata()
                # The rules by folder are of normal dependencies. The device initialization and the root of dense models, whose layers list both vendors, are held in every kind.
                held = STACK[card] if section == "dependencies" else (f"coral-device-{card}", f"coral-shared-{card}")
                for crate in held:
                    self.assertTrue(any(f"`{crate}`" in e and catalog in e.replace(crate_path(catalog), catalog) for e in errs), f"{crate}:\n" + "\n".join(errs))
                own = [e for e in errs if any(f"`{c}`" in e for c in STACK[OTHER[card]])]
                self.assertEqual(own, [])
                print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_a_root_never_uses_the_other_cards_device_initialization(self):  # the layer of the roots lists both
        for card, section in self.cases([(c, s) for c in CARDS for s in ("dependencies", "build-dependencies")]):
            with self.subTest(card=card, section=section):
                self.t.add_dep(crate_path(f"coral-shared-{card}"), crate_path(f"coral-device-{OTHER[card]}"), section)
                errs = [e for e in self.t.strata() if f"`coral-shared-{card}`" in e]
                self.assertTrue(errs, "\n".join(self.t.strata()))
                print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_device_initialization_never_uses_the_other_vendors_backend(self):  # the layer lists all of std/backends
        for card in self.cases(tuple(CARDS)):
            with self.subTest(card=card):
                self.t.add_dep(crate_path(f"coral-device-{card}"), crate_path(f"coral-backend-{VENDOR[OTHER[card]]}"))
                errs = [e for e in self.t.strata() if f"`coral-device-{card}`" in e]
                self.assertTrue(errs, "\n".join(self.t.strata()))
                print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")
