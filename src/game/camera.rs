//! The isometric camera and its WASD pan controller.
//!
//! Pure math + game state — it knows nothing about the GPU. `Scene::extract`
//! turns the projection matrix into the renderer's plain `Camera` each frame.

/// cgmath's projection assumes OpenGL clip space (z in -1..1); wgpu uses 0..1.
/// This corrective matrix bridges the two.
#[rustfmt::skip]
pub const OPENGL_TO_WGPU_MATRIX: cgmath::Matrix4<f32> = cgmath::Matrix4::from_cols(
  cgmath::Vector4::new(1.0, 0.0, 0.0, 0.0),
  cgmath::Vector4::new(0.0, 1.0, 0.0, 0.0),
  cgmath::Vector4::new(0.0, 0.0, 0.5, 0.0),
  cgmath::Vector4::new(0.0, 0.0, 0.5, 1.0),
);

#[derive(Debug)]
pub struct Camera {
  pub eye: cgmath::Point3<f32>,
  pub target: cgmath::Point3<f32>,
  pub up: cgmath::Vector3<f32>,
  pub aspect: f32,
  /// Vertical field of view, in degrees. The classic ARPG look (Diablo, Path
  /// of Exile) uses a *narrow* FOV from a camera placed far back: subtle
  /// perspective foreshortening for depth, without the strong wide-angle
  /// distortion of a first/third-person camera. Smaller FOV (+ camera further
  /// away) = flatter, closer to isometric; larger FOV = more depth.
  pub fovy: f32,
  pub znear: f32,
  pub zfar: f32,
}

impl Camera {
  /// Combined view * projection, already in wgpu clip space.
  pub fn build_view_projection_matrix(&self) -> cgmath::Matrix4<f32> {
    let view = cgmath::Matrix4::look_at_rh(self.eye, self.target, self.up);
    // Perspective projection: this is what Diablo / PoE actually use (NOT
    // orthographic). Distant geometry recedes slightly, giving real depth,
    // while the steep fixed angle keeps the strategic overhead feel.
    let proj = cgmath::perspective(cgmath::Deg(self.fovy), self.aspect, self.znear, self.zfar);
    OPENGL_TO_WGPU_MATRIX * proj * view
  }
}
