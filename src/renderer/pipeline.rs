//! Vertex-buffer layouts and the render-pipeline builder. These are the only
//! places the CPU vertex/instance structs get described to `wgpu`.

use super::InstanceRaw;
use crate::renderer::Vertex;

/// Describes [`Vertex`] (slot 0) to the shader: position, uv, normal.
pub fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
  use std::mem;
  wgpu::VertexBufferLayout {
    array_stride: mem::size_of::<Vertex>() as wgpu::BufferAddress,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: &[
      wgpu::VertexAttribute {
        offset: 0,
        shader_location: 0,
        format: wgpu::VertexFormat::Float32x3,
      },
      wgpu::VertexAttribute {
        offset: mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
        shader_location: 1,
        format: wgpu::VertexFormat::Float32x2,
      },
      wgpu::VertexAttribute {
        offset: mem::size_of::<[f32; 5]>() as wgpu::BufferAddress,
        shader_location: 2,
        format: wgpu::VertexFormat::Float32x3,
      },
    ],
  }
}

/// Describes [`InstanceRaw`] (slot 1): a per-object model matrix (locations
/// 5-8, one `vec4` per row) and normal matrix (locations 9-11).
pub fn instance_layout() -> wgpu::VertexBufferLayout<'static> {
  use std::mem;
  wgpu::VertexBufferLayout {
    array_stride: mem::size_of::<InstanceRaw>() as wgpu::BufferAddress,
    step_mode: wgpu::VertexStepMode::Instance,
    attributes: &[
      wgpu::VertexAttribute {
        offset: 0,
        shader_location: 5,
        format: wgpu::VertexFormat::Float32x4,
      },
      wgpu::VertexAttribute {
        offset: mem::size_of::<[f32; 4]>() as wgpu::BufferAddress,
        shader_location: 6,
        format: wgpu::VertexFormat::Float32x4,
      },
      wgpu::VertexAttribute {
        offset: mem::size_of::<[f32; 8]>() as wgpu::BufferAddress,
        shader_location: 7,
        format: wgpu::VertexFormat::Float32x4,
      },
      wgpu::VertexAttribute {
        offset: mem::size_of::<[f32; 12]>() as wgpu::BufferAddress,
        shader_location: 8,
        format: wgpu::VertexFormat::Float32x4,
      },
      wgpu::VertexAttribute {
        offset: mem::size_of::<[f32; 16]>() as wgpu::BufferAddress,
        shader_location: 9,
        format: wgpu::VertexFormat::Float32x3,
      },
      wgpu::VertexAttribute {
        offset: mem::size_of::<[f32; 19]>() as wgpu::BufferAddress,
        shader_location: 10,
        format: wgpu::VertexFormat::Float32x3,
      },
      wgpu::VertexAttribute {
        offset: mem::size_of::<[f32; 22]>() as wgpu::BufferAddress,
        shader_location: 11,
        format: wgpu::VertexFormat::Float32x3,
      },
    ],
  }
}

/// Build a render pipeline. Kept as a small helper so adding pipelines later
/// (UI, particles, ...) is a one-call affair.
pub fn create_render_pipeline(
  device: &wgpu::Device,
  layout: &wgpu::PipelineLayout,
  color_format: wgpu::TextureFormat,
  depth_format: Option<wgpu::TextureFormat>,
  vertex_layouts: &[wgpu::VertexBufferLayout],
  shader: wgpu::ShaderModuleDescriptor,
) -> wgpu::RenderPipeline {
  let shader = device.create_shader_module(shader);

  device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
    label: Some("Render Pipeline"),
    cache: None,
    layout: Some(layout),
    vertex: wgpu::VertexState {
      module: &shader,
      entry_point: Some("vs_main"),
      buffers: vertex_layouts,
      compilation_options: Default::default(),
    },
    fragment: Some(wgpu::FragmentState {
      module: &shader,
      entry_point: Some("fs_main"),
      targets: &[Some(wgpu::ColorTargetState {
        format: color_format,
        blend: Some(wgpu::BlendState {
          alpha: wgpu::BlendComponent::REPLACE,
          color: wgpu::BlendComponent::REPLACE,
        }),
        write_mask: wgpu::ColorWrites::ALL,
      })],
      compilation_options: Default::default(),
    }),
    primitive: wgpu::PrimitiveState {
      topology: wgpu::PrimitiveTopology::TriangleList,
      strip_index_format: None,
      front_face: wgpu::FrontFace::Ccw,
      cull_mode: Some(wgpu::Face::Back),
      polygon_mode: wgpu::PolygonMode::Fill,
      unclipped_depth: false,
      conservative: false,
    },
    depth_stencil: depth_format.map(|format| wgpu::DepthStencilState {
      format,
      depth_write_enabled: Some(true),
      depth_compare: Some(wgpu::CompareFunction::Less),
      stencil: wgpu::StencilState::default(),
      bias: wgpu::DepthBiasState::default(),
    }),
    multisample: wgpu::MultisampleState {
      count: 1,
      mask: !0,
      alpha_to_coverage_enabled: false,
    },
    multiview_mask: None,
  })
}
