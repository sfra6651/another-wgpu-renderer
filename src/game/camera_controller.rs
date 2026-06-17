use sdl2::keyboard::Keycode;

use crate::game::camera::Camera;

pub struct CameraController {
  speed: f32,
  is_forward_pressed: bool,
  is_backward_pressed: bool,
  is_left_pressed: bool,
  is_right_pressed: bool,
}

impl CameraController {
  pub fn new(speed: f32) -> CameraController {
    CameraController {
      speed,
      is_forward_pressed: false,
      is_backward_pressed: false,
      is_left_pressed: false,
      is_right_pressed: false,
    }
  }

  /// Returns true if the key was one this controller cares about.
  pub fn handle_key(&mut self, key: Keycode, is_pressed: bool) -> bool {
    match key {
      Keycode::W | Keycode::Up => {
        self.is_forward_pressed = is_pressed;
        true
      }
      Keycode::A | Keycode::Left => {
        self.is_left_pressed = is_pressed;
        true
      }
      Keycode::S | Keycode::Down => {
        self.is_backward_pressed = is_pressed;
        true
      }
      Keycode::D | Keycode::Right => {
        self.is_right_pressed = is_pressed;
        true
      }
      _ => false,
    }
  }

  pub fn update_camera(&self, camera: &mut Camera) {
    use cgmath::InnerSpace;

    // Pan across the ground plane (Diablo / PoE style): WASD slide both the eye
    // and target together, so the isometric angle and zoom stay constant while
    // the view scrolls over the world.
    let forward = camera.target - camera.eye;
    let mut ground_forward = cgmath::Vector3::new(forward.x, 0.0, forward.z);
    if ground_forward.magnitude() > 0.0 {
      ground_forward = ground_forward.normalize();
    }
    let right = ground_forward.cross(camera.up).normalize();

    let mut pan = cgmath::Vector3::new(0.0, 0.0, 0.0);
    if self.is_forward_pressed {
      pan += ground_forward;
    }
    if self.is_backward_pressed {
      pan -= ground_forward;
    }
    if self.is_right_pressed {
      pan += right;
    }
    if self.is_left_pressed {
      pan -= right;
    }

    if pan.magnitude() > 0.0 {
      let delta = pan.normalize() * self.speed;
      camera.eye += delta;
      camera.target += delta;
    }
  }
}
