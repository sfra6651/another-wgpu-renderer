//! Entry point + the SDL2 platform shell.
//!
//! This owns the window and runs the classic game loop: drain input, update,
//! render, repeat. All rendering and game logic live below this layer. The
//! window/input library is named only here and in the `WgpuRenderer::new` call
//! — swapping it touches nothing else.

mod assets;
mod game;
mod renderer;

use anyhow::anyhow;
use sdl2::event::{Event, WindowEvent};
use sdl2::keyboard::Keycode;
use sdl2::mouse::MouseButton;

use renderer::WgpuRenderer;

use crate::game::world::World;

fn main() -> anyhow::Result<()> {
  env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn,another_wgpu_renderer=info"))
    .init();

  // --- window ---
  let sdl = sdl2::init().map_err(|e| anyhow!(e))?;
  let video = sdl.video().map_err(|e| anyhow!(e))?;
  let window = video
    .window("another-wgpu-renderer", 1920, 1080)
    .position_centered()
    .metal_view()
    .build()?;

  // Pixel (drawable) size, which is what the GPU surface wants — differs from
  // the logical window size on Retina displays.
  let (width, height) = window.drawable_size();

  let mut renderer: Box<WgpuRenderer> = Box::new(pollster::block_on(WgpuRenderer::new(
    &window, width, height,
  ))?);

  let aspect = width as f32 / height as f32;

  let mut world: Box<World> = Box::new(pollster::block_on(World::new(&mut renderer, aspect))?);

  // --- the game loop ---
  let mut event_pump = sdl.event_pump().map_err(|e| anyhow!(e))?;
  'running: loop {
    for event in event_pump.poll_iter() {
      match event {
        Event::Quit { .. } => break 'running,
        Event::KeyDown {
          keycode: Some(Keycode::Escape),
          ..
        } => break 'running,
        Event::KeyDown {
          keycode: Some(key),
          repeat: false,
          ..
        } => world.handle_key(key, true),
        Event::KeyUp {
          keycode: Some(key), ..
        } => world.handle_key(key, false),
        Event::MouseButtonDown {
          mouse_btn: MouseButton::Right,
          ..
        } => world.set_orbiting(true),
        Event::MouseButtonUp {
          mouse_btn: MouseButton::Right,
          ..
        } => world.set_orbiting(false),
        Event::MouseMotion { xrel, yrel, .. } => {
          world.orbit_camera(xrel as f32, yrel as f32)
        }
        Event::Window {
          win_event: WindowEvent::Resized(..) | WindowEvent::SizeChanged(..),
          ..
        } => {
          let (w, h) = window.drawable_size();
          world.resize(w, h);
        }
        _ => {}
      }
    }

    world.update();
    world.render(&mut *renderer)?;
    // `present()` waits for vsync (Fifo present mode), which paces the loop.
  }

  Ok(())
}
