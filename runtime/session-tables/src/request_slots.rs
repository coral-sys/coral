//! **The request slots of the requests that are served**: what a step reads of a request, in one
//! flat list. The cursor says which cell its next step writes ([`cursor`]), the order which row of
//! the record it has ([`order`]).
pub mod cursor;
pub mod flights;
pub mod proposed_steps;
pub mod order;
pub mod rows;
