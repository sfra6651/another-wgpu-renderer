//! A flat checkerboard floor — purely a visual reference so the player's motion
//! is readable. Each tile is its own entity reusing one of two solid-color
//! unit-quad models, so this also exercises the "one model, many entities" path.

use crate::game::entity::Entity;
use crate::renderer::{MeshData, Vertex, WgpuRenderer};

/// Half-extent in tiles: the grid spans `-EXTENT..=EXTENT` on both axes, so an
/// EXTENT of 8 is a 17x17 board centered on the origin.
const EXTENT: i32 = 8;

const LIGHT: [u8; 4] = [150, 150, 160, 255];
const DARK: [u8; 4] = [60, 60, 70, 255];

/// A 1x1 quad in the XZ plane (y = 0), facing up. Wound CCW as seen from above
/// to match the pipeline's `Ccw` front face + back-face culling.
fn tile_mesh() -> MeshData {
  let h = 0.5;
  let normal = [0.0, 1.0, 0.0];
  let vertices = vec![
    Vertex { position: [-h, 0.0, -h], tex_coords: [0.0, 0.0], normal },
    Vertex { position: [-h, 0.0, h], tex_coords: [0.0, 1.0], normal },
    Vertex { position: [h, 0.0, h], tex_coords: [1.0, 1.0], normal },
    Vertex { position: [h, 0.0, -h], tex_coords: [1.0, 0.0], normal },
  ];
  let indices = vec![0, 1, 2, 0, 2, 3];
  MeshData { vertices, indices }
}

/// Upload the two tile models and return one entity per grid cell, colored as a
/// checkerboard. The caller folds these into the world's entity list.
pub fn spawn(renderer: &mut WgpuRenderer) -> Vec<Entity> {
  let mesh = tile_mesh();
  let light = renderer.create_solid_model(&mesh, LIGHT);
  let dark = renderer.create_solid_model(&mesh, DARK);

  let mut tiles = Vec::new();
  for x in -EXTENT..=EXTENT {
    for z in -EXTENT..=EXTENT {
      let model = if (x + z).rem_euclid(2) == 0 { light } else { dark };
      tiles.push(Entity {
        position: (x as f32, 0.0, z as f32).into(),
        model: Some(model),
        ..Entity::new()
      });
    }
  }
  tiles
}
