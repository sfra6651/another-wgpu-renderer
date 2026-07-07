//! The game: the long-lived top layer. Owns the renderer (the global GPU
//! context) and the active scene. For now it just holds one scene; adding a
//! scene stack / transitions later happens here and touches nothing else.

pub mod camera;
pub mod camera_controller;
pub mod entity;
pub mod floor;
pub mod models;
pub mod world;
