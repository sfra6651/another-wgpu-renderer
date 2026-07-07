use cgmath::{InnerSpace, Quaternion, Rad, Rotation, Rotation3};
use sdl2::keyboard::Keycode;

use crate::game::camera::Camera;

/// Radians of orbit per pixel of mouse drag.
const ORBIT_SENSITIVITY: f32 = 0.005;
/// How close the eye may get to straight-up/straight-down, as `|cos(angle from
/// up)|`. Stops the orbit from flipping over the poles (where `look_at` degenerates).
const PITCH_LIMIT: f32 = 0.985;

pub struct CameraController {
  speed: f32,
  is_forward_pressed: bool,
  is_backward_pressed: bool,
  is_left_pressed: bool,
  is_right_pressed: bool,
  is_orbiting: bool,
}

impl CameraController {
  pub fn new(speed: f32) -> CameraController {
    CameraController {
      speed,
      is_forward_pressed: false,
      is_backward_pressed: false,
      is_left_pressed: false,
      is_right_pressed: false,
      is_orbiting: false,
    }
  }

  /// Begin/end an orbit drag (bound to the right mouse button).
  pub fn set_orbiting(&mut self, active: bool) {
    self.is_orbiting = active;
  }

  /// While orbiting, rotate the eye around the target by a mouse-motion delta.
  /// Yaw spins around world up; pitch tilts around the camera's right axis. The
  /// offset's length is preserved, so this orbits without zooming.
  pub fn orbit(&self, camera: &mut Camera, dx: f32, dy: f32) {
    if !self.is_orbiting {
      return;
    }

    let offset = camera.eye - camera.target;

    // Yaw: drag right spins the camera right around the target.
    let yaw = Quaternion::from_axis_angle(camera.up, Rad(-dx * ORBIT_SENSITIVITY));
    let offset = yaw.rotate_vector(offset);

    // Pitch: rotate around the right axis, skipping the step if it would push us
    // past the pole limit.
    let right = offset.cross(camera.up);
    if right.magnitude() > 1e-4 {
      let pitch = Quaternion::from_axis_angle(right.normalize(), Rad(dy * ORBIT_SENSITIVITY));
      let pitched = pitch.rotate_vector(offset);
      if pitched.normalize().dot(camera.up).abs() < PITCH_LIMIT {
        camera.eye = camera.target + pitched;
        return;
      }
    }

    camera.eye = camera.target + offset;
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
