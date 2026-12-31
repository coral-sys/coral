"""Lint controls: class HttpReply (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "http-reply-callsite"
ROUTES = crate_path("coral-frontend-openai", "src/transport/mod.rs")
PAIR = crate_path("coral-frontend-openai", "src/transport/pair.rs")


class HttpReply(Base):
    """config/lint-rules/http-reply-callsite.toml: only transport/pair.rs makes an HTTP response, with the right that came with its request."""

    def test_a_response_made_in_the_routes_is_refused(self):
        # Negative controls: hyper's response and a body's frame, named in full, brought in by `use`, in a group, by another name, and by the
        # paths under which hyper gives the same types again.
        for code in self.cases((
            'fn planted() { let _ = hyper::Response::new(""); }',
            "use hyper::Response as Planted;",
            "use hyper::{Request as Planted, Response};",
            "fn planted() { let _ = hyper::body::Frame::data(0u8); }",
            "use hyper::body::{Frame as Planted};",
            'fn planted() { let _ = hyper::http::Response::new(""); }',
            "use hyper::http::response::Builder as Planted;",
        )):
            with self.subTest(code=code):
                self.t.append(ROUTES, f"\n{code}\n")
                self.only_vla(RULE, ROUTES)

    def test_a_second_place_that_takes_requests_is_refused(self):
        # Negative control: a service of its own would get requests without a right.
        self.t.append(ROUTES, "\nuse hyper::service::service_fn as planted;\n")
        self.only_vla(RULE, ROUTES)

    def test_a_connection_taken_over_from_hyper_is_refused(self):
        # Negative controls: bytes written to it would be a reply without a right.
        for code in self.cases((
            "use hyper::upgrade::Upgraded as Planted;",
            "fn planted(r: hyper::Request<Incoming>) { let _ = hyper::upgrade::on(r); }",
            "use hyper::upgrade as planted;",
        )):
            with self.subTest(code=code):
                self.t.append(ROUTES, f"\n{code}\n")
                self.only_vla(RULE, ROUTES)

    def test_a_module_of_hyper_brought_in_whole_or_renamed_is_refused(self):
        # Negative controls: these name neither type, and make both reachable by a name that the rule does not know.
        for code in self.cases((
            "use hyper::*;",
            "use hyper as planted;",
            "extern crate hyper as planted;",
            "use hyper::{self as planted};",
            "use hyper::body::*;",
            "use hyper::body as planted;",
            "use hyper::body::{self as planted};",
            "fn planted() { let _ = body::Frame::data(0u8); }",
        )):
            with self.subTest(code=code):
                self.t.append(ROUTES, f"\n{code}\n")
                self.only_vla(RULE, ROUTES)

    def test_no_spelling_of_the_path_hides_it(self):
        # Negative controls: behind a leading `::` after a keyword, behind a local prefix, through a name that a plain `use` brought in,
        # and through two names, one for the other.
        for code in self.cases((
            "use ::hyper::Response as Planted;",
            "fn planted() -> u8 { return ::hyper::Response::new(0u8).into_body(); }",
            "fn planted() { let _ = self::hyper::Response::new(0u8); }",
            "use hyper::body;\nuse body::*;",
            "use hyper::body;\nfn planted() { let _ = self::body::Frame::data(0u8); }",
            "use hyper as a;\nuse a as b;\nfn planted() { let _ = b::Response::new(0u8); }",
            "use hyper::body;\nuse body as a;\nuse a as b;\nfn planted() { let _ = b::Frame::data(0u8); }",
        )):
            with self.subTest(code=code):
                self.t.append(ROUTES, f"\n{code}\n")
                self.only_vla(RULE, ROUTES)

    def test_the_file_that_makes_them_is_the_one_let_off(self):
        # Negative control: the rule sees the real uses, so its exception is the file that is there.
        self.t.judges = (PAIR,)
        self.t.edit("config/lint-rules/http-reply-callsite.toml", f'exclude = ["{PAIR}"]', "exclude = []")
        self.only_vla(RULE, PAIR)
