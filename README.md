# Infinity FLIR

Infinity FLIR turns a Microsoft Flight Simulator 2024 camera view into a thermal
infrared picture. It does not recolor the visible image. It estimates how warm
each pixel would be from the view's depth, the weather and the time of day, then
runs the result through a model of an infrared sensor.

The camera view comes from
[Infinity Viewports](https://github.com/infinity-MSFS/infinity-viewports).
[Infinity Manager](https://github.com/infinity-MSFS/manager) uses both for the
MD-10 HUD's FLIR camera.

## How it works

Each frame goes through four steps, all on the CPU and outside the simulator:

1. **Scene.** Depth gives the distance to each pixel. The sky is cold, the ground
   is warmed by the sun, and distant terrain fades into the temperature of the
   air in between.
2. **Clouds.** The sim's clouds do not write depth, so they are found in the
   color image as bright, white areas and blended in as cold.
3. **Sensor.** Automatic gain, detail enhancement, noise, polarity (white-hot or
   black-hot) and palette (green, gray or ironbow).
4. **Display.** For a HUD, the center square is cropped and resized to an 8-bit
   gray picture.

The sensor defaults to long-wave infrared (8–14 µm). Mid-wave (3–5 µm) is also
available.

## Limitations

- **An approximation.** The model is tuned to look believable, not to measure
  temperatures.
- **No materials or hot objects.** The CPU path only sees depth and color, so
  roads, water and grass at the same distance look alike, and engines and
  vehicles do not glow. The HLSL shaders in this repo describe a fuller model
  with materials, but nothing here runs them yet.
- **Clouds are a guess.** Other bright, white things, such as snow, can be
  mistaken for cloud.
- **Assumes a 0.05 m near plane.** Distances are wrong if you give the viewport
  camera a different one.

## Building

You need [Rust](https://rustup.rs) 1.96 or newer. The live tuner also needs 64-bit
Windows, the MSVC toolchain and the Visual Studio C++ build tools.

```sh
git clone https://github.com/infinity-MSFS/infinity-flir.git
cd infinity-flir
cargo build --workspace --release
cargo test --workspace
```

## Using the pipeline

```toml
[dependencies]
flir-pipeline = { git = "https://github.com/infinity-MSFS/infinity-flir.git" }
flir-types = { git = "https://github.com/infinity-MSFS/infinity-flir.git" }
infinity-viewports-host = { git = "https://github.com/infinity-MSFS/infinity-viewports.git" }
```

The Infinity Viewports README shows how to get a `VideoFrame` from the sim. This
turns one into a thermal picture:

```rust
use flir_pipeline::{Gray, Pipeline, decode};
use flir_types::EnvironmentWire;
use infinity_viewports_host::video::VideoFrame;

/// Turns one viewport frame into a 512x512 thermal picture.
fn develop(pipeline: &mut Pipeline, frame: &VideoFrame, env: &EnvironmentWire) -> Option<Gray> {
    let layer = |role| frame.layers.iter().find(|l| l.role == role);

    let d = layer(decode::ROLE_DEPTH)?;
    let (w, h) = (d.width as usize, d.height as usize);
    let depth = decode::depth_f32(w, h, &d.bytes)?;

    // Color is optional. It is only used to find clouds.
    let rgb = layer(decode::ROLE_COLOR).and_then(|c| {
        decode::linear_rgb(c.format, c.width as usize, c.height as usize, &c.bytes)
    });

    Some(pipeline.develop_square(&depth, w, h, rgb.as_deref(), env, 512))
}
```

- Create one `Pipeline::default()` per stream and keep it. It carries the
  automatic gain from frame to frame, so call it once per new frame.
- Change `pipeline.params` and `pipeline.clouds` at any time to adjust the look.
- Use `develop` instead of `develop_square` for the full frame in RGBA.
- Start from `flir_pipeline::default_env()` and fill in what you know. Leave
  humidity, dew point and sun direction as `NaN` to have them estimated.
  [Environment SimVars](docs/environment-simvars.md) lists the SimVar for each
  field.

## Sending pictures to a gauge

`flir-stream` carries the finished picture from your process to a WASM gauge in
the sim. It compresses each frame and splits it into small text chunks
(`chunks`), and the gauge puts them back together (`Reassembler`). It also defines
the message the gauge sends back with its state and the weather.

It only defines the messages. You provide the connection that carries them. The
crate builds for `wasm32-wasip1`, so both ends can share it.

## Live tuner

`flir-live` shows the color and thermal views side by side, with sliders for the
sensor, clouds, weather and camera:

```sh
cargo run --release -p flir-live -- --bridge path/to/infinity_viewports_bridge.dll
```

Before you run it:

- **Match the DLLs.** Build the Infinity Viewports DLLs from the commit in this
  repo's [`Cargo.lock`](Cargo.lock). Other versions may use a different protocol
  and refuse to connect.
- **Load the core.** The tuner only injects the bridge. The extra view also needs
  `infinity_viewports_core.dll`, which you inject separately with
  `infinity_viewports_host::inject::inject`.

The weather sliders are manual. The tuner does not read the sim's weather.

## Code layout

| Path                   | Contents                                                  |
| ---------------------- | --------------------------------------------------------- |
| `crates/flir-pipeline` | Full path from viewport frame to finished picture         |
| `crates/flir-scene`    | Thermal scene model, on the CPU and as HLSL               |
| `crates/flir-sensor`   | Infrared sensor model, on the CPU and as HLSL             |
| `crates/flir-env`      | Sun position, air temperature, humidity and haze          |
| `crates/flir-stream`   | Frame compression and messages shared with the gauge      |
| `crates/flir-types`    | Settings and environment types                            |
| `crates/flir-live`     | Live tuner                                                |
| `docs`                 | [Thermal model](docs/thermal-model.md) and [SimVars](docs/environment-simvars.md) |

## License

Released under the [MIT License](LICENSE).

Infinity FLIR is not affiliated with or endorsed by Microsoft.
