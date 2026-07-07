# another-wgpu-renderer — Architecture Spec

An isometric action-RPG (Diablo/PoE style) built on a **swappable renderer**.
The guiding rule: the game speaks its own domain + plain math; the renderer owns
all GPU state; only opaque handles cross the boundary. `wgpu` is an
implementation detail the game never sees.

## Layers

```
main.rs            SDL2 shell — owns the window, runs the game loop → Game
  │
game/              the game. Knows: math (cgmath) + SDL input + renderer handles. No wgpu.
  ├ Game           long-lived top layer: owns the renderer + active scene
  ├ Scene          a level: camera + world + lights + loaded handles
  ├ World/Entity   the actual game state — where gameplay grows
  └ camera         isometric orthographic camera + WASD pan
  │
renderer/mod.rs    THE CONTRACT: trait + plain data types. No wgpu.
  ▲
renderer/wgpu/     the backend — the ONLY subtree that names `wgpu::`
  │
assets/            files on disk → CPU MeshData/TextureData. No wgpu.
```

Dependency arrows point **inward** toward `renderer/mod.rs`. `game` and `assets`
depend on the contract; the wgpu backend depends on the contract; nothing
depends on the backend except one line in `main.rs`/`game`.

## The boundary (the whole point)

Swapping the renderer must be a contained change. Three things keep it honest:

1. **Plain-data contract.** Everything in `renderer/mod.rs` is math + data —
   handles, `Vertex`, `MeshData`, `TextureData`, `FrameView`, `Camera`, `Light`,
   `Renderable`. No `wgpu` type appears in any signature the game can see.
2. **Trait object.** `Game` holds `Box<dyn Renderer>`. The compiler exposes only
   the `Renderer` trait past construction, so the game *can't* reach into the
   backend even by accident.
3. **Lexical rule.** `wgpu::` must not appear outside `src/renderer/wgpu/`.
   (Grep-checkable; optional CI guard.)

Swapping backends = write another `impl Renderer` + change one constructor line.

## The contract (`renderer/mod.rs`)

```rust
// Opaque handles — the game holds these, never GPU buffers.
struct MeshHandle(u32);  struct TextureHandle(u32);  struct MaterialHandle(u32);

// Vertex layout shared by the asset loader and the shaders.
struct Vertex { position: [f32;3], tex_coords: [f32;2], normal: [f32;3] }

// CPU data uploaded once, at load time.
struct MeshData    { vertices: Vec<Vertex>, indices: Vec<u32> }
struct TextureData { width: u32, height: u32, rgba: Vec<u8> }
struct MaterialDesc { diffuse: TextureHandle }

// Submitted fresh every frame (pure, owned data).
struct Camera     { view_proj: [[f32;4];4], position: [f32;3] }
struct Light      { position: [f32;3], color: [f32;3] }
struct Renderable { mesh: MeshHandle, material: MaterialHandle, transform: [[f32;4];4] }
struct FrameView  { camera: Camera, lights: Vec<Light>, objects: Vec<Renderable> }

trait Renderer {
  fn load_mesh(&mut self, &MeshData) -> MeshHandle;
  fn load_texture(&mut self, &TextureData) -> TextureHandle;
  fn create_material(&mut self, &MaterialDesc) -> MaterialHandle;
  fn resize(&mut self, width: u32, height: u32);
  fn render(&mut self, &FrameView) -> anyhow::Result<()>;
}
```

## Lifetimes & ownership

- **GPU context** (device, queue, surface, pipeline) — tied to the *window*,
  expensive. Created once, lives in the backend for the whole run. **Global.**
- **GPU resources** (meshes, textures, materials) — live in handle-indexed pools
  in the backend. The **scene** owns the *handles* and their load/unload
  lifecycle; the backend owns the *memory*.
- **Scene state** (camera, lights, world/entities) — owned by the active scene,
  handed to the renderer each frame as a `FrameView`. Per-scene.

## Windowing & the game loop

**SDL2** (`sdl2` 0.38, built from source via the `bundled` + `static-link`
features) owns the window and input. Chosen over winit for the classic
imperative loop and built-in gamepad/audio/haptics an ARPG will want. The window
library is named in exactly two places — `main.rs` and the `WgpuRenderer::new`
call — so swapping it again touches nothing else.

The loop is plain and imperative:

```
loop {
  for event in event_pump.poll_iter() { … forward input, handle resize/quit }
  game.update();      // scene advances (camera pan, later: AI, turns)
  game.render();      // present() blocks on vsync → paces the loop
}
```

- The wgpu surface is built from SDL's window via `raw-window-handle` 0.6
  (`SurfaceTargetUnsafe::from_display_and_window`); the backend depends on
  `raw-window-handle`, never on `sdl2`.
- Build note: `.cargo/config.toml` sets `CMAKE_POLICY_VERSION_MINIMUM=3.5` so the
  bundled SDL2's old CMake script configures under modern CMake.

## Per-frame data flow

```
game.update()              scene advances (camera pan, later: AI, turns)
game.render()
   frame = scene.extract()      World → FrameView (camera + lights + objects)
   renderer.render(&frame)      backend writes uniforms, builds instance
                                buffer, encodes one pass, draws each object
```

`extract` is the seam between game and renderer: it flattens entities into a flat
`Vec<Renderable>` and converts the camera to matrices. The renderer is otherwise
stateless per frame.

## Rendering specifics

- **One pipeline:** textured + lit (`shader.wgsl`). Bind groups: `@group(0)`
  material (texture+sampler), `@group(1)` camera, `@group(2)` lights.
- **Lights:** one uniform holding `count` + a fixed `array<Light, 16>`
  (`MAX_LIGHTS`). The fragment shader loops `0..count`. Add a light = push to
  `Scene.lights`. Backend struct `LightsUniform`/`LightRaw` mirror the WGSL with
  16-byte-alignment padding.
- **Instancing / draw:** one `InstanceRaw` (model + normal matrix) per object,
  packed into a single per-frame instance buffer; each object is one
  `draw_indexed` selecting its instance by range. Correct and simple; not yet
  batched by mesh.
- **Normal matrix:** upper-left 3×3 of the model matrix. Valid for translation +
  rotation + uniform scale; add inverse-transpose if non-uniform scale appears.
- **Camera:** orthographic (no perspective foreshortening = isometric look);
  `ortho_height` controls zoom; `OPENGL_TO_WGPU_MATRIX` bridges clip-space.

## Asset pipeline

`assets/` decodes OBJ (via `tobj`) and images (via `image`) into `CpuModel`
(`MeshData` + `TextureData`) — **no GPU calls**. The scene then uploads via the
renderer to get handles (`Scene::upload_model`). Asset files live in
`<crate>/assets/<dir>/`, resolved with `CARGO_MANIFEST_DIR`.

## Extending (you stay in `game/`)

| Want to… | Do this |
| --- | --- |
| Add an entity | push to `world.entities` in `scene.rs` |
| Add a model | `assets::load_model(...)` → `upload_model(...)`, store a `Model`, point entities at its index |
| Add a light | push to `Scene.lights` |
| Game logic (move/AI/turns) | `Scene::update` + `world.rs` |
| New visual pass (UI, particles) | new `impl`-internal pipeline in `renderer/wgpu/` + extend the contract if the game must drive it |

## Deferred (cheap when needed; none touch the game)

- Freeing handles on scene exit + **generational handles** — needed once scenes
  *transition* (reused slots could alias). Handles are opaque, so this stays
  inside the backend.
- **Batching** identical meshes into a single instanced draw call — an
  optimization; current one-draw-per-object is fine for hundreds.
- **Scene manager / stack** — the seam exists (`Game` holds one `Scene`); the
  machinery (transitions, loading) is not built yet.
- **CI grep-guard** asserting `wgpu::` stays inside `renderer/wgpu/`.

## Conventions

- Rust edition 2024, 2-space indent (`rustfmt.toml`).
- Dependency-heavy code (`image`, `tobj`) is optimized even in debug
  (`profile.dev.package."*"`) so asset loading stays fast.
- Controls: **WASD/arrows** pan, **Esc** quits.
