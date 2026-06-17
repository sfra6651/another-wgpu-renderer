// Vertex shader

struct InstanceInput {
  @location(5) model_matrix_0: vec4<f32>,
  @location(6) model_matrix_1: vec4<f32>,
  @location(7) model_matrix_2: vec4<f32>,
  @location(8) model_matrix_3: vec4<f32>,
  @location(9) normal_matrix_0: vec3<f32>,
  @location(10) normal_matrix_1: vec3<f32>,
  @location(11) normal_matrix_2: vec3<f32>,
};

struct CameraUniform {
  view_pos: vec4<f32>,
  view_proj: mat4x4<f32>,
};
@group(1) @binding(0)
var<uniform> camera: CameraUniform;

// A single point light. Must match `LightRaw` in the wgpu backend.
struct Light {
  position: vec3<f32>,
  color: vec3<f32>,
};
// All lights for this frame: a count + a fixed-size array. Must match
// `LightsUniform` (and MAX_LIGHTS) in the wgpu backend.
struct Lights {
  count: u32,
  lights: array<Light, 16>,
};
@group(2) @binding(0)
var<uniform> lights: Lights;

struct VertexInput {
  @location(0) position: vec3<f32>,
  @location(1) tex_coords: vec2<f32>,
  @location(2) normal: vec3<f32>,
};

struct VertexOutput {
  @builtin(position) clip_position: vec4<f32>,
  @location(0) tex_coords: vec2<f32>,
  @location(1) world_normal: vec3<f32>,
  @location(2) world_position: vec3<f32>,
};

@vertex
fn vs_main(model: VertexInput, instance: InstanceInput) -> VertexOutput {
  let model_matrix = mat4x4<f32>(
    instance.model_matrix_0,
    instance.model_matrix_1,
    instance.model_matrix_2,
    instance.model_matrix_3,
  );
  let normal_matrix = mat3x3<f32>(
    instance.normal_matrix_0,
    instance.normal_matrix_1,
    instance.normal_matrix_2,
  );

  var out: VertexOutput;
  out.tex_coords = model.tex_coords;
  out.world_normal = normal_matrix * model.normal;
  let world_position = model_matrix * vec4<f32>(model.position, 1.0);
  out.world_position = world_position.xyz;
  out.clip_position = camera.view_proj * world_position;
  return out;
}

// Fragment shader

@group(0) @binding(0)
var t_diffuse: texture_2d<f32>;
@group(0) @binding(1)
var s_diffuse: sampler;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
  let object_color = textureSample(t_diffuse, s_diffuse, in.tex_coords);
  let normal = normalize(in.world_normal);
  let view_dir = normalize(camera.view_pos.xyz - in.world_position);

  // A small global ambient term so unlit faces aren't pure black.
  var lighting = vec3<f32>(0.05);

  // Accumulate diffuse + specular from every light this frame.
  for (var i = 0u; i < lights.count; i = i + 1u) {
    let light = lights.lights[i];
    let light_dir = normalize(light.position - in.world_position);

    let diffuse_strength = max(dot(normal, light_dir), 0.0);

    let half_dir = normalize(view_dir + light_dir);
    let specular_strength = pow(max(dot(normal, half_dir), 0.0), 32.0);

    lighting += light.color * (diffuse_strength + specular_strength);
  }

  let result = lighting * object_color.xyz;
  return vec4<f32>(result, object_color.a);
}
