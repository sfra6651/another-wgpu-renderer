use sdl2::keyboard::Keycode;

use crate::{
  game::{camera::Camera, camera_controller::CameraController, entity::Entity},
  renderer::{Light, Renderable},
};

pub struct World {
  entities: Vec<Entity>,
  renderables: Vec<Renderable>,
  lights: Vec<Light>,
  camera: Camera,
  camera_controller: CameraController,
}

impl World {
  pub fn new(aspect: f32) -> anyhow::Result<Self> {
    let camera = Camera {
      eye: (20.0, 20.0, 20.0).into(),
      target: (0.0, 0.0, 0.0).into(),
      up: cgmath::Vector3::unit_y(),
      aspect,
      fovy: 25.0,
      znear: 0.1,
      zfar: 100.0,
    };

    //    let cpu_model = assets::load_model(
    //      "Meshy_AI_Azure_Ultramarine_Ass_0530044330_texture_obj",
    //      "Meshy_AI_Azure_Ultramarine_Ass_0530044330_texture.obj",
    //    )
    //    .await?;

    Ok(Self {
      entities: Vec::new(),
      renderables: Vec::new(),
      lights: Vec::new(),
      camera,
      camera_controller: CameraController::new(0.2),
    })
  }

  fn add_entity(&mut self, entity: Entity) {
    if entity.is_renderable {}
    self.entities.push(entity);
  }

  fn render(&self) -> anyhow::Result<()> {
    Ok(())
  }

  fn handle_key(&mut self, key: Keycode, is_pressed: bool) {
    //    self.camera_controller.handle_key(key, is_pressed);
    let player = self.entities.iter_mut().find(|e| e.is_player).unwrap();
    match key {
      Keycode::W => player.move_z(0.1),
      Keycode::A => player.move_x(0.1),
      Keycode::S => player.move_z(-0.1),
      Keycode::D => player.move_x(-0.1),
      _ => {}
    }
  }

  fn resize(&mut self, width: u32, height: u32) {
    self.camera.aspect = width as f32 / height.max(1) as f32;
  }

  fn update(&mut self) {
    self.camera_controller.update_camera(&mut self.camera);
  }
}
