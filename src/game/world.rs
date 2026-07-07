use sdl2::keyboard::Keycode;

use crate::{
  game::{
    camera::Camera, camera_controller::CameraController, entity::Entity, floor,
    models::ModelId, models::Models,
  },
  renderer::{Camera as FrameCamera, FrameView, Light, Renderable, WgpuRenderer},
};

pub struct World {
  entities: Vec<Entity>,
  models: Models,
  camera: Camera,
  camera_controller: CameraController,
}

impl World {
  pub async fn new(renderer: &mut WgpuRenderer, aspect: f32) -> anyhow::Result<Self> {
    let camera = Camera {
      eye: (20.0, 20.0, 20.0).into(),
      target: (0.0, 0.0, 0.0).into(),
      up: cgmath::Vector3::unit_y(),
      aspect,
      fovy: 25.0,
      znear: 0.1,
      zfar: 100.0,
    };

    // Load every model onto the GPU once, up front.
    let models = Models::load(renderer).await?;

    // A player to drive around, plus a light so it's visible.
    let mut entities = vec![
      Entity {
        is_player: true,
        model: Some(models[ModelId::Ultramarine]),
        ..Entity::new()
      },
      Entity {
        position: (5.0, 8.0, 5.0).into(),
        light_color: Some([1.0, 1.0, 1.0]),
        ..Entity::new()
      },
    ];

    // A checkerboard floor so movement is readable.
    entities.extend(floor::spawn(renderer));

    Ok(Self {
      entities,
      models,
      camera,
      camera_controller: CameraController::new(0.2),
    })
  }

  pub fn add_entity(&mut self, entity: Entity) {
    self.entities.push(entity);
  }

  /// Build this frame's `FrameView` by *querying* the entity store, then hand it
  /// to the renderer. Nothing is cached: renderables are the entities that have a
  /// model, lights are the entities that have a `light_color`. The store is the
  /// only state; these two lists are derived fresh each frame.
  pub fn render(&self, renderer: &mut WgpuRenderer) -> anyhow::Result<()> {
    let objects: Vec<Renderable> = self
      .entities
      .iter()
      .filter_map(|e| {
        Some(Renderable {
          model: e.model?,
          transform: e.transform(),
        })
      })
      .collect();

    let lights: Vec<Light> = self
      .entities
      .iter()
      .filter_map(|e| {
        Some(Light {
          position: e.position,
          color: e.light_color?,
        })
      })
      .collect();

    let frame = FrameView {
      camera: FrameCamera {
        view_proj: self.camera.build_view_projection_matrix().into(),
        position: self.camera.eye.into(),
      },
      lights: &lights,
      objects: &objects,
    };
    renderer.render(frame)
  }

  pub fn handle_key(&mut self, key: Keycode, _is_pressed: bool) {
    let Some(player) = self.entities.iter_mut().find(|e| e.is_player) else {
      return;
    };
    match key {
      Keycode::W => player.move_z(0.1),
      Keycode::A => player.move_x(0.1),
      Keycode::S => player.move_z(-0.1),
      Keycode::D => player.move_x(-0.1),
      _ => {}
    }
  }

  /// Start/stop a right-drag camera orbit.
  pub fn set_orbiting(&mut self, active: bool) {
    self.camera_controller.set_orbiting(active);
  }

  /// Feed a mouse-motion delta into the orbit (no-op unless orbiting).
  pub fn orbit_camera(&mut self, dx: f32, dy: f32) {
    self.camera_controller.orbit(&mut self.camera, dx, dy);
  }

  pub fn resize(&mut self, width: u32, height: u32) {
    self.camera.aspect = width as f32 / height.max(1) as f32;
  }

  pub fn update(&mut self) {
    self.camera_controller.update_camera(&mut self.camera);
  }
}
