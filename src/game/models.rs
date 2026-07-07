//! The typed model catalog.
//!
//! All models the game uses are loaded onto the GPU once at startup and named
//! by the [`ModelId`] enum. `ModelId` is the single source of truth for *what*
//! exists; [`Models`] maps each id to its uploaded [`ModelHandle`]. Lookups are
//! infallible (every id has a slot, filled at load) and O(1) — `models[id]`.

use crate::renderer::{ModelHandle, WgpuRenderer};

/// Every model the game loads. Add a variant here, give it a path in `source`,
/// and it loads automatically — no other edits needed.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ModelId {
  Ultramarine,
}

impl ModelId {
  /// The full list, in slot order. Drives loading and indexing.
  pub const ALL: [ModelId; 1] = [ModelId::Ultramarine];

  /// Path to the model's OBJ, relative to the `assets/` directory.
  fn source(self) -> &'static str {
    match self {
      ModelId::Ultramarine => {
        "Meshy_AI_Azure_Ultramarine_Ass_0530044330_texture_obj/\
         Meshy_AI_Azure_Ultramarine_Ass_0530044330_texture.obj"
      }
    }
  }
}

/// Handles to every loaded model, indexed by `ModelId as usize`.
pub struct Models {
  handles: [ModelHandle; ModelId::ALL.len()],
}

impl Models {
  /// Upload every model in [`ModelId::ALL`] and record its handle.
  pub async fn load(renderer: &mut WgpuRenderer) -> anyhow::Result<Self> {
    let mut handles = [ModelHandle::default(); ModelId::ALL.len()];
    for id in ModelId::ALL {
      handles[id as usize] = renderer.load_model_obj(id.source()).await?;
    }
    Ok(Self { handles })
  }
}

impl std::ops::Index<ModelId> for Models {
  type Output = ModelHandle;
  fn index(&self, id: ModelId) -> &ModelHandle {
    &self.handles[id as usize]
  }
}
