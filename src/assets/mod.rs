//! Asset loading: files on disk -> CPU-side data the renderer can upload.
//!
//! This layer decodes OBJ/PNG/JPEG into the contract's plain types
//! ([`MeshData`], [`TextureData`]). It depends on the renderer contract for
//! those types but contains **no `wgpu`** — uploading to the GPU is the
//! renderer's job (see `Scene::new`, which loads here then uploads).

use std::io::{BufReader, Cursor};
use std::path::{Path, PathBuf};

use anyhow::Result;
use image::GenericImageView;

use crate::renderer::{MeshData, TextureData, Vertex};

/// One material's CPU data (just its diffuse texture, for now).
pub struct CpuMaterial {
  pub diffuse: TextureData,
}

/// One mesh plus the index of the material it uses.
pub struct CpuMesh {
  pub data: MeshData,
  pub material: usize,
}

/// A loaded model: its meshes and the materials they reference.
pub struct CpuModel {
  pub meshes: Vec<CpuMesh>,
  pub materials: Vec<CpuMaterial>,
}

/// Root of the on-disk asset tree (`<crate>/assets`).
fn assets_dir() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR")).join("assets")
}

/// Decode an image file at `<dir>/<file>` into RGBA8.
fn load_texture(dir: &Path, file: &str) -> Result<TextureData> {
  let path = dir.join(file);
  let bytes = std::fs::read(&path)
    .map_err(|e| anyhow::anyhow!("reading texture {}: {e}", path.display()))?;
  let img = image::load_from_memory(&bytes)?;
  let (width, height) = img.dimensions();
  Ok(TextureData {
    width,
    height,
    rgba: img.to_rgba8().into_raw(),
  })
}

/// Load an OBJ (and its referenced MTL + textures) from `assets/<rel_path>`.
/// Textures and the MTL are resolved relative to the OBJ's own directory.
pub async fn load_model(rel_path: &str) -> Result<CpuModel> {
  let obj_path = assets_dir().join(rel_path);
  let dir = obj_path.parent().map(Path::to_path_buf).unwrap_or_else(assets_dir);
  let obj_text = std::fs::read_to_string(&obj_path)
    .map_err(|e| anyhow::anyhow!("reading obj {}: {e}", obj_path.display()))?;
  let mtl_dir = dir.clone();

  let (models, obj_materials) = tobj::load_obj_buf_async(
    &mut BufReader::new(Cursor::new(obj_text)),
    &tobj::LoadOptions {
      triangulate: true,
      single_index: true,
      ..Default::default()
    },
    move |mtl_name| {
      let dir = mtl_dir.clone();
      async move {
        let text = std::fs::read_to_string(dir.join(&mtl_name)).unwrap();
        tobj::load_mtl_buf(&mut BufReader::new(Cursor::new(text)))
      }
    },
  )
  .await?;

  let mut materials = Vec::new();
  for m in obj_materials? {
    materials.push(CpuMaterial {
      diffuse: load_texture(&dir, &m.diffuse_texture)?,
    });
  }

  let meshes = models
    .iter()
    .map(|m| {
      let mesh = &m.mesh;
      let vertex_count = mesh.positions.len() / 3;
      let vertices = (0..vertex_count)
        .map(|i| Vertex {
          position: [
            mesh.positions[i * 3],
            mesh.positions[i * 3 + 1],
            mesh.positions[i * 3 + 2],
          ],
          tex_coords: [mesh.texcoords[i * 2], 1.0 - mesh.texcoords[i * 2 + 1]],
          normal: if mesh.normals.is_empty() {
            [0.0, 0.0, 0.0]
          } else {
            [
              mesh.normals[i * 3],
              mesh.normals[i * 3 + 1],
              mesh.normals[i * 3 + 2],
            ]
          },
        })
        .collect();

      CpuMesh {
        data: MeshData {
          vertices,
          indices: mesh.indices.clone(),
        },
        material: mesh.material_id.unwrap_or(0),
      }
    })
    .collect();

  Ok(CpuModel { meshes, materials })
}
