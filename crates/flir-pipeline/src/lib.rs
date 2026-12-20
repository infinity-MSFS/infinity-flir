// Copyright (c) 2026 Infinity Simulations LLC.
// SPDX-License-Identifier: MIT

//! The headless FLIR develop — `flir-live`'s per-frame path without egui, for
//! a production consumer (the Infinity Manager).
//!
//! ```text
//! viewports frame ──► depth (R32F) ─┐
//!                 └─► colour (R11G11B10 / RGBA16F) ─► clouds ─┐
//! EnvironmentWire ──► Environment ──► depth_to_scene ─────────►┴─► SensorState ─► gray
//!                                                       crop/resample ◄──┘
//! ```
//!
//! * [`Pipeline`] holds everything that must persist across frames (the
//!   sensor's AGC/FPN state, the radiance tables). Develop ONCE per new
//!   stream frame: every call advances the AGC and the noise frame counter.
//! * [`decode`] turns the stream's raw layer bytes into floats.
//! * [`clouds`] is the colour-buffer cloud composite (clouds never write
//!   depth, so the depth-only scene would see straight through them).
//! * [`Gray::crop_square`] cuts the centre square and resamples it — a nose
//!   camera whose VERTICAL fov is a square display's field gives exactly
//!   that field in its centre `h × h` (square pixels), so this is the whole
//!   projection a collimated HUD needs.
//!
//! Pure std: no viewports, no OS calls.

pub mod clouds;
pub mod decode;

use flir_env::Environment;
use flir_env::planck::RadianceLut;
use flir_scene::cpu::{depth_to_scene, depth_to_scene_into};
use flir_sensor::Sensor;
use flir_sensor::cpu::{RgbaFrame, ScalarFrame, SensorState};
use flir_types::{Band, EnvironmentWire, Palette, SensorParams};

pub use clouds::CloudParams;

/// The tuned default sensor look (flir-live's preset): clip 0.03, plateau
/// 0.33, gamma 5.5, brightness 0.52, strong detail enhancement, no noise.
pub fn preset_params() -> SensorParams {
    SensorParams {
        agc: 1,
        agc_clip: 0.030,
        agc_plateau: 0.33,
        agc_speed: 1.0,
        gamma: 5.5,
        brightness: 0.52,
        detail: 1,
        detail_gain: 2.75,
        noise: 1,
        noise_sigma: 0.0,
        column_fpn: 1,
        ..SensorParams::default()
    }
}

/// [`preset_params`] for a display that tints the picture itself (a HUD):
/// GRAY palette, so channel 0 is the intensity; AGC smoothed over a few
/// frames so a streamed picture does not pump.
pub fn hud_params() -> SensorParams {
    SensorParams {
        palette_u8: Palette::Gray as u8,
        agc_speed: 0.35,
        ..preset_params()
    }
}

/// A clear, temperate default environment (flir-live's), for fields the
/// caller does not know.
pub fn default_env() -> EnvironmentWire {
    EnvironmentWire {
        ambient_temp_c: 15.0,
        pressure_hpa: 1013.0,
        humidity_pct: f32::NAN,
        dewpoint_c: f32::NAN,
        visibility_m: 20_000.0,
        precip_kind: 0,
        in_cloud: 0,
        _pad: [0; 2],
        precip_rate: 0.0,
        wind_dir_deg: 0.0,
        wind_speed_ms: 0.0,
        lat_deg: 47.6,
        lon_deg: -122.3,
        alt_m: 600.0,
        ground_alt_m: 100.0,
        utc_unix_s: 1_718_928_000.0 + 13.0 * 3600.0,
        sun_dir: [f32::NAN; 3],
    }
}

/// An 8-bit gray picture, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl Gray {
    /// Intensity of a sensor image. With the GRAY palette every channel is
    /// the intensity; with a coloured one the brightest channel stands in.
    pub fn from_rgba(img: &RgbaFrame, palette: Palette) -> Gray {
        let data = img
            .rgba
            .chunks_exact(4)
            .map(|p| match palette {
                Palette::Gray => p[0],
                _ => p[0].max(p[1]).max(p[2]),
            })
            .collect();
        Gray {
            w: img.w,
            h: img.h,
            data,
        }
    }

    /// A black `size × size` picture.
    pub fn blank(size: usize) -> Gray {
        let size = size.max(1);
        Gray {
            w: size,
            h: size,
            data: vec![0; size * size],
        }
    }

    /// The centre `min(w,h)` square, area-resampled to `size × size`.
    pub fn crop_square(&self, size: usize) -> Gray {
        square(&self.data, self.w, self.h, 1, size, |p| p[0])
    }
}

/// The centre `min(w,h)` square of a `w × h` image with `ch` bytes per
/// pixel, reduced to one value per pixel by `value` and area-resampled to
/// `size × size`. Row-parallel.
fn square(
    src: &[u8],
    w: usize,
    h: usize,
    ch: usize,
    size: usize,
    value: impl Fn(&[u8]) -> u8 + Sync,
) -> Gray {
    let side = w.min(h);
    let size = size.max(1);
    if side == 0 || src.len() < w * h * ch {
        return Gray::blank(size);
    }
    let (x0, y0) = ((w - side) / 2, (h - side) / 2);
    let scale = side as f32 / size as f32;
    let mut data = vec![0u8; size * size];
    flir_sensor::par::rows(&mut data, size, |oy, row| {
        let sy0 = y0 + (oy as f32 * scale) as usize;
        let sy1 = (y0 + ((oy + 1) as f32 * scale).ceil() as usize)
            .min(y0 + side)
            .max(sy0 + 1);
        for (ox, out) in row.iter_mut().enumerate() {
            let sx0 = x0 + (ox as f32 * scale) as usize;
            let sx1 = (x0 + ((ox + 1) as f32 * scale).ceil() as usize)
                .min(x0 + side)
                .max(sx0 + 1);
            let (mut sum, mut n) = (0u32, 0u32);
            for sy in sy0..sy1.min(h) {
                let row = sy * w;
                for sx in sx0..sx1.min(w) {
                    let i = (row + sx) * ch;
                    sum += u32::from(value(&src[i..i + ch]));
                    n += 1;
                }
            }
            *out = (sum + n / 2).checked_div(n).unwrap_or(0) as u8;
        }
    });
    Gray {
        w: size,
        h: size,
        data,
    }
}

/// The persistent develop state. One per stream.
pub struct Pipeline {
    sensor_state: SensorState,
    lut_lwir: RadianceLut,
    lut_mwir: RadianceLut,
    /// The sensor look. Change freely between frames.
    pub params: SensorParams,
    /// The cloud composite's knobs.
    pub clouds: CloudParams,
    /// Working buffers, kept so a frame allocates only what it returns: the
    /// centre square's depth and colour, the scene, the developed picture.
    depth: Vec<f32>,
    rgb: Vec<f32>,
    scene: ScalarFrame,
    gray: Vec<u8>,
}

impl Default for Pipeline {
    fn default() -> Self {
        Self::new(hud_params())
    }
}

impl Pipeline {
    pub fn new(params: SensorParams) -> Pipeline {
        Pipeline {
            sensor_state: SensorState::default(),
            lut_lwir: RadianceLut::build(Band::Lwir),
            lut_mwir: RadianceLut::build(Band::Mwir),
            params,
            clouds: CloudParams::default(),
            depth: Vec::new(),
            rgb: Vec::new(),
            scene: ScalarFrame {
                w: 0,
                h: 0,
                data: Vec::new(),
            },
            gray: Vec::new(),
        }
    }

    /// Forget AGC history (e.g. after the stream restarts on a new scene).
    pub fn reset(&mut self) {
        self.sensor_state.reset();
    }

    fn lut(&self) -> &RadianceLut {
        if self.params.band_u8 == Band::Mwir as u8 {
            &self.lut_mwir
        } else {
            &self.lut_lwir
        }
    }

    /// Develop one frame. `depth` is the stream's reversed-Z R32F layer,
    /// `w × h`; `rgb` the colour layer as linear RGB (`w × h × 3`), used only
    /// for clouds and skipped when absent or mis-sized.
    pub fn develop(
        &mut self,
        depth: &[f32],
        w: usize,
        h: usize,
        rgb: Option<&[f32]>,
        env: &EnvironmentWire,
    ) -> RgbaFrame {
        let env = Environment::from_wire(env);
        let mut scene = depth_to_scene(depth, w, h, &env, self.lut());
        if let Some(rgb) = rgb {
            clouds::composite(&mut scene, rgb, &env, self.lut(), &self.clouds);
        }
        self.sensor_state.process(&scene, &Sensor::new(self.params))
    }

    /// [`develop`](Self::develop), reduced to the display's square gray
    /// picture. Only the centre square is shown, so only it is developed:
    /// the sides of a wide frame would cost nearly half the time at 16:9 and
    /// skew the AGC with scenery the display never shows.
    pub fn develop_square(
        &mut self,
        depth: &[f32],
        w: usize,
        h: usize,
        rgb: Option<&[f32]>,
        env: &EnvironmentWire,
        size: usize,
    ) -> Gray {
        let rgb = rgb.filter(|c| c.len() == w * h * 3);
        let side = w.min(h);
        if side == 0 || depth.len() != w * h {
            return Gray::blank(size);
        }
        if side == w && side == h {
            return self.gray_square(depth, rgb, side, env, size);
        }
        let (x0, y0) = ((w - side) / 2, (h - side) / 2);
        let mut square_depth = std::mem::take(&mut self.depth);
        let mut square_rgb = std::mem::take(&mut self.rgb);
        crop(depth, w, 1, x0, y0, side, &mut square_depth);
        if let Some(c) = rgb {
            crop(c, w, 3, x0, y0, side, &mut square_rgb);
        }
        let rgb = rgb.map(|_| &square_rgb[..]);
        let gray = self.gray_square(&square_depth, rgb, side, env, size);
        self.depth = square_depth;
        self.rgb = square_rgb;
        gray
    }

    /// [`develop_square`](Self::develop_square) straight from the stream's
    /// layer bytes: `depth` a little-endian R32F layer and `colour` an HDR
    /// layer in a format [`decode::rgb_region`] knows, both `w × h`. Only
    /// the centre square is decoded at all, which is what a stream consumer
    /// wants: nothing is converted that the display will not show.
    ///
    /// A blank picture for a short depth layer; a colour layer that does not
    /// decode only loses the clouds.
    pub fn develop_layers(
        &mut self,
        depth: &[u8],
        colour: Option<(u32, &[u8])>,
        w: usize,
        h: usize,
        env: &EnvironmentWire,
        size: usize,
    ) -> Gray {
        let side = w.min(h);
        let (x0, y0) = ((w - side) / 2, (h - side) / 2);
        let mut square_depth = std::mem::take(&mut self.depth);
        let mut square_rgb = std::mem::take(&mut self.rgb);
        let gray = if decode::depth_region(w, h, depth, x0, y0, side, side, &mut square_depth) {
            let rgb = colour
                .filter(|(fmt, bytes)| {
                    decode::rgb_region(*fmt, w, h, bytes, x0, y0, side, side, &mut square_rgb)
                })
                .map(|_| &square_rgb[..]);
            self.gray_square(&square_depth, rgb, side, env, size)
        } else {
            Gray::blank(size)
        };
        self.depth = square_depth;
        self.rgb = square_rgb;
        gray
    }

    /// Develops a `side × side` depth (and colour) square and resamples it
    /// to the display's `size × size`.
    fn gray_square(
        &mut self,
        depth: &[f32],
        rgb: Option<&[f32]>,
        side: usize,
        env: &EnvironmentWire,
        size: usize,
    ) -> Gray {
        let env = Environment::from_wire(env);
        let lut = if self.params.band_u8 == Band::Mwir as u8 {
            &self.lut_mwir
        } else {
            &self.lut_lwir
        };
        depth_to_scene_into(depth, side, side, &env, lut, &mut self.scene);
        if let Some(rgb) = rgb {
            clouds::composite(&mut self.scene, rgb, &env, lut, &self.clouds);
        }
        // One intensity byte a pixel: with a coloured palette, its brightest
        // channel ([`Gray::from_rgba`]'s rule).
        self.sensor_state
            .process_gray(&self.scene, &Sensor::new(self.params), &mut self.gray);
        square(&self.gray, side, side, 1, size, |p| p[0])
    }
}

/// The `side × side` square at `(x0, y0)` of a row-major image `w` pixels
/// wide with `ch` values per pixel, into `out`.
fn crop(src: &[f32], w: usize, ch: usize, x0: usize, y0: usize, side: usize, out: &mut Vec<f32>) {
    out.clear();
    out.reserve(side * side * ch);
    for y in y0..y0 + side {
        let row = (y * w + x0) * ch;
        out.extend_from_slice(&src[row..row + side * ch]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_square_takes_the_centre_and_resamples() {
        // 8x4: left two columns 0, centre 4 columns 200, right two 0.
        let mut data = vec![0u8; 32];
        for y in 0..4 {
            for x in 2..6 {
                data[y * 8 + x] = 200;
            }
        }
        let g = Gray { w: 8, h: 4, data };
        let sq = g.crop_square(2);
        assert_eq!((sq.w, sq.h), (2, 2));
        assert!(sq.data.iter().all(|&v| v == 200), "{:?}", sq.data);
    }

    #[test]
    fn a_sky_and_ground_frame_develops_to_the_requested_square() {
        let (w, h) = (64, 36);
        // Top half sky (0), bottom half ground at ~500 m (0.05 / 500).
        let depth: Vec<f32> = (0..w * h)
            .map(|i| if i / w < h / 2 { 0.0 } else { 1e-4 })
            .collect();
        let mut p = Pipeline::default();
        let g = p.develop_square(&depth, w, h, None, &default_env(), 32);
        assert_eq!((g.w, g.h, g.data.len()), (32, 32, 32 * 32));
        let top: u32 = g.data[..32 * 4].iter().map(|&v| u32::from(v)).sum();
        let bottom: u32 = g.data[32 * 28..].iter().map(|&v| u32::from(v)).sum();
        assert_ne!(top, bottom, "sky and ground must not develop identically");
    }

    /// The byte path decodes only the centre square, and develops the same
    /// picture the float path does from the whole decoded layers.
    #[test]
    fn layers_develop_to_the_picture_their_decoded_floats_do() {
        let (w, h) = (96usize, 54usize);
        let depth: Vec<f32> = (0..w * h)
            .map(|i| {
                if i / w < h / 3 {
                    0.0
                } else {
                    1e-4 + (i % w) as f32 * 3e-6
                }
            })
            .collect();
        let depth_bytes: Vec<u8> = depth.iter().flat_map(|d| d.to_le_bytes()).collect();
        // A colour layer with a bright white band: clouds.
        let colour: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let v: u32 = if (i / w) % 9 < 3 { 15 << 6 } else { 12 << 6 };
                (v | v << 11 | (v >> 1) << 22).to_le_bytes()
            })
            .collect();
        let fmt = decode::DXGI_R11G11B10_FLOAT;
        let rgb = decode::linear_rgb(fmt, w, h, &colour).unwrap();
        let (mut a, mut b) = (Pipeline::default(), Pipeline::default());
        for _ in 0..3 {
            let from_floats = a.develop_square(&depth, w, h, Some(&rgb), &default_env(), 40);
            let from_bytes =
                b.develop_layers(&depth_bytes, Some((fmt, &colour)), w, h, &default_env(), 40);
            assert_eq!(from_floats, from_bytes);
        }
        // An unknown colour format only loses the clouds; a short depth is blank.
        let plain = Pipeline::default().develop_square(&depth, w, h, None, &default_env(), 40);
        let no_clouds = Pipeline::default().develop_layers(
            &depth_bytes,
            Some((99, &colour)),
            w,
            h,
            &default_env(),
            40,
        );
        assert_eq!(plain, no_clouds);
        let short = Pipeline::default().develop_layers(&[0; 8], None, w, h, &default_env(), 40);
        assert_eq!(short, Gray::blank(40));
    }
}
