//! The interfaces that give a graph's numbers a meaning: an op family ([`op::OpSpec`]) and a
//! rewrite law ([`law::LawSpec`]), linked as type-level lists ([`list::IdList`]). No list is
//! central: an id is looked up in the lists that the caller wrote ([`specs::check_graph_specs`]).
pub mod law;
pub mod list;
pub mod op;
pub mod specs;
pub mod text;
