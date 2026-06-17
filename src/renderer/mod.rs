//! The wgpu backend: the one subtree allowed to say `wgpu::`.
//!
//! It owns the GPU *context* (device/queue/surface/pipeline — created once,
//! long-lived) and the GPU *resource pools* (meshes/textures/materials, indexed
//! by the opaque handles from the contract). Scenes load resources into these
//! pools and submit a [`FrameView`] each frame; this file turns that into draw
//! calls.

use cgmath::Vector3;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use wgpu::util::DeviceExt;

mod pipeline;
mod texture;

use texture::Texture;

/// Opaque handle to a mesh living in the renderer's pools.
///
/// The game holds handles, never GPU buffers. The inner index is private so
/// only the renderer can mint or dereference one.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MeshHandle(u32);

/// Opaque handle to an uploaded texture.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextureHandle(u32);

/// Opaque handle to a material (a texture + its bind group).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MaterialHandle(u32);

/// The vertex format shared by the asset loader and the shaders.
///
/// It lives in the contract because asset data must be produced in exactly the
/// layout the shader expects. The matching `wgpu` vertex-buffer description
/// stays in the backend (`renderer/wgpu/pipeline.rs`).
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
  pub position: [f32; 3],
  pub tex_coords: [f32; 2],
  pub normal: [f32; 3],
}

/// CPU-side mesh, handed to the renderer once at load time.
pub struct MeshData {
  pub vertices: Vec<Vertex>,
  pub indices: Vec<u32>,
}

/// CPU-side, already-decoded RGBA8 texture.
pub struct TextureData {
  pub width: u32,
  pub height: u32,
  pub rgba: Vec<u8>,
}

/// How to build a material out of already-uploaded textures.
pub struct MaterialDesc {
  pub diffuse: TextureHandle,
}

/// The camera for a single frame, already reduced to matrices by the game.
pub struct Camera {
  /// Combined view * projection (already in wgpu clip space).
  pub view_proj: [[f32; 4]; 4],
  /// World-space eye position, used for specular highlights.
  pub position: [f32; 3],
}

/// A single point light for a single frame.
#[derive(Copy, Clone)]
pub struct Light {
  pub position: Vector3<f32>,
  pub color: [f32; 3],
}

/// One thing to draw this frame: a mesh + material at a transform.
#[derive(Copy, Clone)]
pub struct Renderable {
  pub mesh: MeshHandle,
  pub material: MaterialHandle,
  /// Model matrix (world transform).
  pub transform: [[f32; 4]; 4],
}

/// Everything the renderer needs to draw one frame. Borrows the scene's data
/// (lights and the reused render list) so no per-frame allocation is needed —
/// see `Scene::extract`.
pub struct FrameView<'a> {
  pub camera: Camera,
  pub lights: &'a [Light],
  pub objects: &'a [Renderable],
}

/// Maximum simultaneous lights. Matches the array size in `shader.wgsl`.
const MAX_LIGHTS: usize = 16;

const IDENTITY: [[f32; 4]; 4] = [
  [1.0, 0.0, 0.0, 0.0],
  [0.0, 1.0, 0.0, 0.0],
  [0.0, 0.0, 1.0, 0.0],
  [0.0, 0.0, 0.0, 1.0],
];

// --- GPU-side uniform / instance layouts -----------------------------------
// These mirror the structs declared in `shader.wgsl`; the `_pad` fields satisfy
// WGSL's 16-byte alignment rules. They never leave this module.

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
  view_position: [f32; 4],
  view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct LightRaw {
  position: [f32; 3],
  _pad0: f32,
  color: [f32; 3],
  _pad1: f32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct LightsUniform {
  count: u32,
  _pad: [u32; 3],
  lights: [LightRaw; MAX_LIGHTS],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct InstanceRaw {
  model: [[f32; 4]; 4],
  normal: [[f32; 3]; 3],
}

// --- GPU resource pool entries ---------------------------------------------

struct GpuMesh {
  vertex_buffer: wgpu::Buffer,
  index_buffer: wgpu::Buffer,
  num_indices: u32,
}

struct GpuMaterial {
  bind_group: wgpu::BindGroup,
}

/// The concrete wgpu implementation of [`Renderer`].
pub struct WgpuRenderer {
  surface: wgpu::Surface<'static>,
  device: wgpu::Device,
  queue: wgpu::Queue,
  config: wgpu::SurfaceConfiguration,
  is_surface_configured: bool,

  render_pipeline: wgpu::RenderPipeline,
  depth_texture: Texture,

  // Global per-frame uniforms, updated from the FrameView each render().
  camera_buffer: wgpu::Buffer,
  camera_bind_group: wgpu::BindGroup,
  lights_buffer: wgpu::Buffer,
  lights_bind_group: wgpu::BindGroup,

  // Kept so materials can be built after construction.
  texture_bind_group_layout: wgpu::BindGroupLayout,

  // Resource pools, indexed by the handles handed back to the game.
  meshes: Vec<GpuMesh>,
  textures: Vec<Texture>,
  materials: Vec<GpuMaterial>,
}

impl WgpuRenderer {
  pub async fn new<W>(window: &W, width: u32, height: u32) -> anyhow::Result<Self>
  where
    W: HasWindowHandle + HasDisplayHandle,
  {
    let descriptor = wgpu::InstanceDescriptor {
      backends: wgpu::Backends::PRIMARY,
      flags: Default::default(),
      memory_budget_thresholds: Default::default(),
      backend_options: Default::default(),
      display: None,
    };
    let instance = wgpu::Instance::new(descriptor);

    // SAFETY: `main` keeps the window alive for the whole program and drops the
    // renderer (and therefore this surface) before the window. We extract raw
    // handles so the surface can be `'static`, which suits the long-lived
    // renderer better than borrowing the window. `window` provides both the
    // window and display handles (wgpu 29 requires the display handle here or
    // on the instance).
    let surface = unsafe {
      instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::from_display_and_window(
        window, window,
      )?)?
    };

    let adapter = instance
      .request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::default(),
        compatible_surface: Some(&surface),
        force_fallback_adapter: false,
      })
      .await?;

    let (device, queue) = adapter
      .request_device(&wgpu::DeviceDescriptor {
        label: None,
        required_features: wgpu::Features::empty(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        required_limits: wgpu::Limits::default(),
        memory_hints: Default::default(),
        trace: wgpu::Trace::Off,
      })
      .await?;

    let surface_caps = surface.get_capabilities(&adapter);
    // The shader assumes an sRGB surface.
    let surface_format = surface_caps
      .formats
      .iter()
      .find(|f| f.is_srgb())
      .copied()
      .unwrap_or(surface_caps.formats[0]);

    let config = wgpu::SurfaceConfiguration {
      usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
      format: surface_format,
      width: width.max(1),
      height: height.max(1),
      present_mode: surface_caps.present_modes[0],
      alpha_mode: surface_caps.alpha_modes[0],
      view_formats: vec![],
      desired_maximum_frame_latency: 2,
    };

    // --- bind group layouts ---
    let texture_bind_group_layout =
      device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("texture_bind_group_layout"),
        entries: &[
          wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
              multisampled: false,
              view_dimension: wgpu::TextureViewDimension::D2,
              sample_type: wgpu::TextureSampleType::Float { filterable: true },
            },
            count: None,
          },
          wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
          },
        ],
      });

    let camera_bind_group_layout =
      device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("camera_bind_group_layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
          binding: 0,
          visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        }],
      });

    let lights_bind_group_layout =
      device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lights_bind_group_layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
          binding: 0,
          visibility: wgpu::ShaderStages::FRAGMENT,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        }],
      });

    // --- camera + lights uniform buffers (start empty, filled each frame) ---
    let camera_uniform = CameraUniform {
      view_position: [0.0; 4],
      view_proj: IDENTITY,
    };
    let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
      label: Some("camera_buffer"),
      contents: bytemuck::cast_slice(&[camera_uniform]),
      usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: Some("camera_bind_group"),
      layout: &camera_bind_group_layout,
      entries: &[wgpu::BindGroupEntry {
        binding: 0,
        resource: camera_buffer.as_entire_binding(),
      }],
    });

    let lights_uniform = LightsUniform {
      count: 0,
      _pad: [0; 3],
      lights: [LightRaw {
        position: [0.0; 3],
        _pad0: 0.0,
        color: [0.0; 3],
        _pad1: 0.0,
      }; MAX_LIGHTS],
    };
    let lights_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
      label: Some("lights_buffer"),
      contents: bytemuck::cast_slice(&[lights_uniform]),
      usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let lights_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: Some("lights_bind_group"),
      layout: &lights_bind_group_layout,
      entries: &[wgpu::BindGroupEntry {
        binding: 0,
        resource: lights_buffer.as_entire_binding(),
      }],
    });

    let depth_texture = Texture::create_depth_texture(&device, &config, "depth_texture");

    // --- the one render pipeline (textured + lit) ---
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
      label: Some("render_pipeline_layout"),
      bind_group_layouts: &[
        Some(&texture_bind_group_layout),
        Some(&camera_bind_group_layout),
        Some(&lights_bind_group_layout),
      ],
      immediate_size: 0,
    });
    let render_pipeline = pipeline::create_render_pipeline(
      &device,
      &pipeline_layout,
      config.format,
      Some(Texture::DEPTH_FORMAT),
      &[pipeline::vertex_layout(), pipeline::instance_layout()],
      wgpu::ShaderModuleDescriptor {
        label: Some("shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../shader.wgsl").into()),
      },
    );

    // Configure the surface now so the first frame can draw without waiting on
    // a resize event.
    surface.configure(&device, &config);

    Ok(Self {
      surface,
      device,
      queue,
      config,
      is_surface_configured: true,
      render_pipeline,
      depth_texture,
      camera_buffer,
      camera_bind_group,
      lights_buffer,
      lights_bind_group,
      texture_bind_group_layout,
      meshes: Vec::new(),
      textures: Vec::new(),
      materials: Vec::new(),
    })
  }

  /// Pack the frame's camera into the GPU uniform.
  fn write_camera(&self, camera: &Camera) {
    let uniform = CameraUniform {
      view_position: [
        camera.position[0],
        camera.position[1],
        camera.position[2],
        1.0,
      ],
      view_proj: camera.view_proj,
    };
    self
      .queue
      .write_buffer(&self.camera_buffer, 0, bytemuck::cast_slice(&[uniform]));
  }

  /// Pack the frame's lights into the single lights uniform (array + count).
  fn write_lights(&self, lights: &[Light]) {
    let mut uniform = LightsUniform {
      count: 0,
      _pad: [0; 3],
      lights: [LightRaw {
        position: [0.0; 3],
        _pad0: 0.0,
        color: [0.0; 3],
        _pad1: 0.0,
      }; MAX_LIGHTS],
    };
    let n = lights.len().min(MAX_LIGHTS);
    uniform.count = n as u32;
    for (slot, light) in uniform.lights[..n].iter_mut().zip(lights) {
      slot.position = *light.position.as_ref();
      slot.color = light.color;
    }
    self
      .queue
      .write_buffer(&self.lights_buffer, 0, bytemuck::cast_slice(&[uniform]));
  }

  fn load_mesh(&mut self, data: &MeshData) -> MeshHandle {
    let vertex_buffer = self
      .device
      .create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("mesh_vertex_buffer"),
        contents: bytemuck::cast_slice(&data.vertices),
        usage: wgpu::BufferUsages::VERTEX,
      });
    let index_buffer = self
      .device
      .create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("mesh_index_buffer"),
        contents: bytemuck::cast_slice(&data.indices),
        usage: wgpu::BufferUsages::INDEX,
      });
    let handle = MeshHandle(self.meshes.len() as u32);
    self.meshes.push(GpuMesh {
      vertex_buffer,
      index_buffer,
      num_indices: data.indices.len() as u32,
    });
    handle
  }

  fn load_texture(&mut self, data: &TextureData) -> TextureHandle {
    let texture = Texture::from_rgba(
      &self.device,
      &self.queue,
      data.width,
      data.height,
      &data.rgba,
      "texture",
    );
    let handle = TextureHandle(self.textures.len() as u32);
    self.textures.push(texture);
    handle
  }

  fn create_material(&mut self, desc: &MaterialDesc) -> MaterialHandle {
    let texture = &self.textures[desc.diffuse.0 as usize];
    let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: Some("material_bind_group"),
      layout: &self.texture_bind_group_layout,
      entries: &[
        wgpu::BindGroupEntry {
          binding: 0,
          resource: wgpu::BindingResource::TextureView(&texture.view),
        },
        wgpu::BindGroupEntry {
          binding: 1,
          resource: wgpu::BindingResource::Sampler(&texture.sampler),
        },
      ],
    });
    let handle = MaterialHandle(self.materials.len() as u32);
    self.materials.push(GpuMaterial { bind_group });
    handle
  }

  fn resize(&mut self, width: u32, height: u32) {
    if width > 0 && height > 0 {
      self.config.width = width;
      self.config.height = height;
      self.surface.configure(&self.device, &self.config);
      self.is_surface_configured = true;
      self.depth_texture =
        Texture::create_depth_texture(&self.device, &self.config, "depth_texture");
    }
  }

  pub fn load_model_obj(&mut self) {}

  pub fn render(&mut self, frame: FrameView) -> anyhow::Result<()> {
    if !self.is_surface_configured {
      return Ok(());
    }

    self.write_camera(&frame.camera);
    self.write_lights(frame.lights);

    // One instance per object, packed in submission order. Each draw call below
    // selects its own instance by range, so they all share this one buffer.
    let instances: Vec<InstanceRaw> = frame
      .objects
      .iter()
      .map(|o| InstanceRaw {
        model: o.transform,
        normal: normal_matrix(&o.transform),
      })
      .collect();

    let instance_buffer = (!instances.is_empty()).then(|| {
      self
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
          label: Some("instance_buffer"),
          contents: bytemuck::cast_slice(&instances),
          usage: wgpu::BufferUsages::VERTEX,
        })
    });

    let output = match self.surface.get_current_texture() {
      wgpu::CurrentSurfaceTexture::Success(t) => t,
      wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
        self.surface.configure(&self.device, &self.config);
        t
      }
      wgpu::CurrentSurfaceTexture::Outdated => {
        self.surface.configure(&self.device, &self.config);
        return Ok(());
      }
      wgpu::CurrentSurfaceTexture::Timeout
      | wgpu::CurrentSurfaceTexture::Occluded
      | wgpu::CurrentSurfaceTexture::Validation => return Ok(()),
      wgpu::CurrentSurfaceTexture::Lost => anyhow::bail!("surface lost"),
    };

    let view = output
      .texture
      .create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = self
      .device
      .create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("render_encoder"),
      });

    {
      let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("render_pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
          view: &view,
          resolve_target: None,
          depth_slice: None,
          ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color {
              r: 0.1,
              g: 0.2,
              b: 0.3,
              a: 1.0,
            }),
            store: wgpu::StoreOp::Store,
          },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
          view: &self.depth_texture.view,
          depth_ops: Some(wgpu::Operations {
            load: wgpu::LoadOp::Clear(1.0),
            store: wgpu::StoreOp::Store,
          }),
          stencil_ops: None,
        }),
        occlusion_query_set: None,
        timestamp_writes: None,
        multiview_mask: None,
      });

      pass.set_pipeline(&self.render_pipeline);
      pass.set_bind_group(1, &self.camera_bind_group, &[]);
      pass.set_bind_group(2, &self.lights_bind_group, &[]);

      if let Some(instance_buffer) = &instance_buffer {
        pass.set_vertex_buffer(1, instance_buffer.slice(..));
        for (i, object) in frame.objects.iter().enumerate() {
          let mesh = &self.meshes[object.mesh.0 as usize];
          let material = &self.materials[object.material.0 as usize];
          pass.set_bind_group(0, &material.bind_group, &[]);
          pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
          pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
          let instance = i as u32;
          pass.draw_indexed(0..mesh.num_indices, 0, instance..instance + 1);
        }
      }
    }

    self.queue.submit(std::iter::once(encoder.finish()));
    output.present();
    Ok(())
  }
}

/// The normal matrix is the upper-left 3x3 of the model matrix. This is correct
/// for translation + rotation (+ uniform scale); add an inverse-transpose here
/// if you ever introduce non-uniform scaling.
fn normal_matrix(model: &[[f32; 4]; 4]) -> [[f32; 3]; 3] {
  [
    [model[0][0], model[0][1], model[0][2]],
    [model[1][0], model[1][1], model[1][2]],
    [model[2][0], model[2][1], model[2][2]],
  ]
}
