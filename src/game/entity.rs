use cgmath::{Deg, InnerSpace, Quaternion, Rotation3, Vector3};

use crate::renderer::ModelHandle;

#[derive(Debug)]
pub struct Entity {
  pub is_player: bool,

  pub position: Vector3<f32>,
  pub rotation: Quaternion<f32>,
  /// `Some` => this entity is drawn with that model. The `Option` *is* the
  /// "renderable" flag — a renderable is just an entity whose `model` is set.
  pub model: Option<ModelHandle>,
  /// `Some` => this entity emits a point light of that color.
  pub light_color: Option<[f32; 3]>,
}

impl Entity {
  pub fn new() -> Entity {
    Entity {
      is_player: false,
      position: [0.0; 3].into(),
      rotation: [0.0, 0.0, 0.0, 1.0].into(),
      model: None,
      light_color: None,
    }
  }
  /// This entity's model (world) matrix.
  pub fn transform(&self) -> [[f32; 4]; 4] {
    let m = cgmath::Matrix4::from_translation(self.position) * cgmath::Matrix4::from(self.rotation);
    m.into()
  }

  pub fn move_x(&mut self, d: f32) {
    self.position.x += d;
    self.position.z += d;
  }

  pub fn move_y(&mut self, d: f32) {
    self.position.y += d;
  }

  pub fn move_z(&mut self, d: f32) {
    self.position.z += d;
  }

  pub fn rotate_x(&mut self, degrees: f32) {
    let spin = Quaternion::from_axis_angle(Vector3::unit_x(), Deg(degrees));
    self.rotation = (spin * self.rotation).normalize();
  }

  pub fn rotate_y(&mut self, degrees: f32) {
    let spin = Quaternion::from_axis_angle(Vector3::unit_y(), Deg(degrees));
    self.rotation = (spin * self.rotation).normalize();
  }

  pub fn rotate_z(&mut self, degrees: f32) {
    let spin = Quaternion::from_axis_angle(Vector3::unit_z(), Deg(degrees));
    self.rotation = (spin * self.rotation).normalize();
  }
}
