// Copyright (c) 2026 Infinity Simulations LLC.
// SPDX-License-Identifier: MIT

//! Cloud compositing: from the sim's own cloud layer when the stream has
//! it ([`composite_layer`]), else from the colour layer ([`composite`],
//! moved from flir-live).
//!
//! The sim's cloud layer is two pictures the capture finds beside the nose
//! view's depth: the cloud's opacity (0 clear, 1 opaque) and the depth in
//! metres with the cloud's range folded in. Measured on MSFS 2024 1.9.37,
//! 30 Dec 2026: opacity 0 everywhere under a clear sky, 0.99 over 99.6 % of
//! the sky under overcast with the deck 5 to 44 km away, partial under
//! scattered cloud, and about 0 on the ground in all three. It is the
//! sim's own answer, by day and by night, where the colour test below sees
//! nothing in a dark sky and cannot tell a white cloud from white paint.
//!
//! What follows is the colour test, kept for a stream without the layer.
//!
//! The sim renders volumetric clouds into the nose colour target but they
//! never write depth, so the depth-only scene develops straight through
//! them. Cloud pixels are flagged as bright (relative to a high luminance
//! percentile) AND desaturated (white — excludes blue sky and coloured
//! terrain), and cold cloud radiance at the cloud altitude's air
//! temperature is blended in, obscuring what is behind — which is how a real
//! LWIR sensor sees thick water cloud too.
//!
//! "Bright and white" is also runway paint, snow, concrete and a white roof.
//! Tested against the whole picture, the composite painted the runway's
//! numbers and stripes as cold cloud (measured on a daytime frame from
//! runway 36: 16 % of the ground's pixels). So only sky is tested unless
//! [`CloudParams::over_ground`] says otherwise, and a surface keeps the
//! temperature the scene gave it. The cost is a cloud between the camera and
//! terrain, which this test cannot tell from the terrain it covers.

use flir_env::Environment;
use flir_env::planck::RadianceLut;
use flir_sensor::cpu::ScalarFrame;
use flir_sensor::par;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CloudParams {
    pub enabled: bool,
    /// Brightness, relative to the 98th luminance percentile, where a pixel
    /// starts to count as cloud.
    pub thresh: f32,
    /// Saturation below which a pixel is "white".
    pub sat: f32,
    pub gain: f32,
    /// Altitude whose air temperature the cloud radiates at, metres.
    pub alt_m: f32,
    /// Whether a pixel with geometry behind it may be cloud. Off, only sky
    /// is tested: on a surface the test also matches paint, snow and
    /// concrete (the module header).
    pub over_ground: bool,
}

impl Default for CloudParams {
    fn default() -> Self {
        Self {
            enabled: true,
            thresh: 0.6,
            sat: 0.15,
            gain: 1.0,
            alt_m: 3000.0,
            over_ground: false,
        }
    }
}

/// Where the picture looks, for the height a cloud pixel is at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    /// Vertical field of the picture, degrees.
    pub vfov_deg: f32,
    /// The optical axis above the horizon, degrees.
    pub pitch_deg: f32,
    /// Bank, right wing down positive, degrees.
    pub bank_deg: f32,
}

impl View {
    /// Sine of the elevation above the horizon of the ray through pixel
    /// `(x, y)` of a `side × side` picture (square pixels).
    fn sin_elevation(&self, side: usize, x: usize, y: usize) -> f32 {
        let fin = |v: f32| if v.is_finite() { v } else { 0.0 };
        let half = (fin(self.vfov_deg).clamp(1.0, 140.0).to_radians() * 0.5).tan();
        let n = side.max(1) as f32;
        let right = ((x as f32 + 0.5) / n * 2.0 - 1.0) * half;
        let up = (1.0 - (y as f32 + 0.5) / n * 2.0) * half;
        let (sb, cb) = fin(self.bank_deg).to_radians().sin_cos();
        let (sp, cp) = fin(self.pitch_deg).to_radians().sin_cos();
        // Banked right, the right of the picture looks lower.
        let up = up * cb - right * sb;
        (sp + cp * up) / (1.0 + right * right + up * up).sqrt()
    }
}

/// The sim's cloud layer for one frame, both the scene's size.
#[derive(Debug, Clone, Copy)]
pub struct CloudLayer<'a> {
    /// 0 clear to 1 opaque.
    pub opacity: &'a [f32],
    /// Metres to what the pixel shows, cloud included.
    pub range_m: &'a [f32],
}

/// Opacity below this is the layer's own noise on a clear pixel (measured
/// 0.0002 on the ground under overcast).
const CLEAR_OPACITY: f32 = 0.004;
/// The layer's far clamp is 65504 m; a range that is not a number, or
/// nothing, is taken as this far.
const FAR_RANGE_M: f32 = 60_000.0;
/// Air stops cooling with height about here; a cloud is not put above it.
const TROPOPAUSE_M: f32 = 11_000.0;

/// Blend the sim's clouds into `scene` (square, `layer` its size).
///
/// A cloud pixel radiates as air at the cloud's own height: the aircraft's
/// plus the range up the pixel's ray when `view` is known, else
/// [`CloudParams::alt_m`]. Between it and the camera is the same atmosphere
/// the scene's surfaces are seen through, over the cloud's range. What is
/// left of the pixel behind shows through by the cloud's opacity, so a
/// thin cloud dims a surface and a thick one replaces it, and inside cloud
/// (opacity 1 at no range) the picture is the air's own temperature.
pub fn composite_layer(
    scene: &mut ScalarFrame,
    layer: &CloudLayer,
    view: Option<&View>,
    env: &Environment,
    lut: &RadianceLut,
    p: &CloudParams,
) {
    let (w, n) = (scene.w, scene.w * scene.h);
    if !p.enabled || w == 0 || scene.data.len() < n {
        return;
    }
    if layer.opacity.len() < n || layer.range_m.len() < n {
        return;
    }
    let ext = env.extinction_per_m(flir_types::Band::Lwir);
    let ceiling = TROPOPAUSE_M.max(env.alt_m);
    par::rows(&mut scene.data[..n], w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let a = layer.opacity[i];
            if !a.is_finite() || a <= CLEAR_OPACITY {
                continue;
            }
            let a = (a * p.gain).min(1.0);
            let r = layer.range_m[i];
            let r = if r.is_finite() && r > 0.0 {
                r.min(FAR_RANGE_M)
            } else {
                FAR_RANGE_M
            };
            let alt = match view {
                Some(v) => env.alt_m + r * v.sin_elevation(w, x, y),
                None => p.alt_m,
            };
            let alt = if alt.is_finite() {
                alt.clamp(env.ground_alt_m.min(ceiling), ceiling)
            } else {
                p.alt_m
            };
            let l_cloud = lut.lookup(env.air_temp_at(alt));
            let l_path = lut.lookup(env.air_temp_at((env.alt_m + alt) * 0.5));
            let tau = (-ext * r).exp();
            let seen = tau * l_cloud + (1.0 - tau) * l_path;
            *out = a * seen + (1.0 - a) * *out;
        }
    });
}

/// Reversed-Z depth at or below this is sky: nothing was drawn there
/// (`flir_scene::cpu::depth_to_scene`'s rule).
const SKY_DEPTH: f32 = 1e-6;

/// Blend cloud radiance into `scene` from linear `rgb`, where `depth` (the
/// reversed-Z layer `scene` was made from) allows it. All three the same
/// size.
pub fn composite(
    scene: &mut ScalarFrame,
    depth: &[f32],
    rgb: &[f32],
    env: &Environment,
    lut: &RadianceLut,
    p: &CloudParams,
) {
    let n = scene.w * scene.h;
    if !p.enabled || rgb.len() < n * 3 || scene.data.len() < n || depth.len() < n {
        return;
    }
    let mut samp: Vec<f32> = rgb
        .chunks_exact(3)
        .step_by(17)
        .map(|c| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])
        .filter(|v| v.is_finite())
        .collect();
    let refl = percentile(&mut samp, 0.98).max(1e-4);
    let l_cloud = lut.lookup(env.air_temp_at(p.alt_m));
    let w = scene.w;
    par::rows(&mut scene.data[..n], w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let d = depth[y * w + x];
            let sky = d.is_finite() && d <= SKY_DEPTH;
            if !p.over_ground && !sky {
                continue;
            }
            let i = (y * w + x) * 3;
            let (r, g, b) = (rgb[i], rgb[i + 1], rgb[i + 2]);
            if !(r.is_finite() && g.is_finite() && b.is_finite()) {
                continue;
            }
            let maxc = r.max(g).max(b);
            let minc = r.min(g).min(b);
            let sat = if maxc > 1e-4 {
                (maxc - minc) / maxc
            } else {
                0.0
            };
            let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let bright = smoothstep(p.thresh, p.thresh + 0.35, lum / refl);
            let white = 1.0 - smoothstep(p.sat, p.sat + 0.2, sat);
            let op = (bright * white * p.gain).clamp(0.0, 1.0);
            if op > 0.0 {
                *out = op * l_cloud + (1.0 - op) * *out;
            }
        }
    });
}

/// Smoothstep (Hermite) between `e0` and `e1`.
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).abs().max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `p`-quantile of `v` (reorders it). `p` in [0,1].
pub fn percentile(v: &mut [f32], p: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let idx = ((v.len() as f32 - 1.0) * p.clamp(0.0, 1.0)).round() as usize;
    let (_, nth, _) = v.select_nth_unstable_by(idx.min(v.len() - 1), |a, b| {
        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
    });
    *nth
}

#[cfg(test)]
mod tests {
    use super::*;
    use flir_types::Band;

    /// A frame whose top half is sky and bottom half ground, brown all over
    /// (too saturated to be cloud) with one white patch in each half.
    fn frame() -> (usize, Vec<f32>, Vec<f32>, [usize; 2]) {
        let (w, h) = (16usize, 16usize);
        let depth: Vec<f32> = (0..w * h)
            .map(|i| if i / w < h / 2 { 0.0 } else { 1e-3 })
            .collect();
        let patches = [2 * w + 3, 12 * w + 3];
        let mut rgb: Vec<f32> = (0..w * h).flat_map(|_| [0.2, 0.1, 0.05]).collect();
        for p in patches {
            rgb[p * 3..p * 3 + 3].fill(1.0);
        }
        (w, depth, rgb, patches)
    }

    fn composited(over_ground: bool) -> (Vec<f32>, [usize; 2]) {
        let (w, depth, rgb, patches) = frame();
        let mut scene = ScalarFrame {
            w,
            h: depth.len() / w,
            data: vec![7.0; depth.len()],
        };
        let env = Environment::from_wire(&crate::default_env());
        let lut = RadianceLut::build(Band::Lwir);
        let p = CloudParams {
            over_ground,
            ..CloudParams::default()
        };
        composite(&mut scene, &depth, &rgb, &env, &lut, &p);
        (scene.data, patches)
    }

    /// White on a surface is paint, not cloud: the surface keeps the
    /// radiance the scene gave it, and white in the sky is still cloud.
    #[test]
    fn white_on_the_ground_is_not_cloud() {
        let (scene, [sky, ground]) = composited(false);
        assert_ne!(scene[sky], 7.0, "a white sky pixel is cloud");
        assert_eq!(scene[ground], 7.0, "a white ground pixel is left alone");
        let changed = scene.iter().filter(|&&v| v != 7.0).count();
        assert_eq!(changed, 1, "nothing else is touched");
    }

    fn layer_scene(
        opacity: f32,
        range_m: f32,
        view: Option<&View>,
        tweak: impl Fn(&mut flir_types::EnvironmentWire),
    ) -> Vec<f32> {
        let side = 8usize;
        let mut scene = ScalarFrame {
            w: side,
            h: side,
            data: vec![7.0; side * side],
        };
        let mut wire = crate::default_env();
        tweak(&mut wire);
        let env = Environment::from_wire(&wire);
        let lut = RadianceLut::build(Band::Lwir);
        let layer = CloudLayer {
            opacity: &vec![opacity; side * side],
            range_m: &vec![range_m; side * side],
        };
        composite_layer(
            &mut scene,
            &layer,
            view,
            &env,
            &lut,
            &CloudParams::default(),
        );
        scene.data
    }

    /// A clear layer leaves the scene alone, an opaque one replaces it, and
    /// a thin one lies between the two in proportion.
    #[test]
    fn the_layers_opacity_is_how_much_of_the_scene_is_replaced() {
        let clear = layer_scene(0.0, 65504.0, None, |_| {});
        assert!(clear.iter().all(|&v| v == 7.0));
        let opaque = layer_scene(1.0, 8000.0, None, |_| {})[0];
        assert_ne!(opaque, 7.0);
        let half = layer_scene(0.5, 8000.0, None, |_| {})[0];
        assert!(
            (half - (opaque + 7.0) * 0.5).abs() < 1e-4,
            "{half} {opaque}"
        );
        // A layer that is not numbers is no cloud, not a NaN picture.
        let nan = layer_scene(f32::NAN, f32::NAN, None, |_| {});
        assert!(nan.iter().all(|&v| v == 7.0));
    }

    /// With the view known a cloud is as cold as the air where it is: the
    /// top of a level picture looks up, so its cloud is higher and colder
    /// than the bottom's, and a nearer cloud is lower and warmer.
    #[test]
    fn a_cloud_is_as_cold_as_the_air_at_its_own_height() {
        let level = View {
            vfov_deg: 30.0,
            pitch_deg: 5.0,
            bank_deg: 0.0,
        };
        let far = layer_scene(1.0, 20_000.0, Some(&level), |_| {});
        assert!(far[0] < far[7 * 8], "top {} bottom {}", far[0], far[7 * 8]);
        let near = layer_scene(1.0, 2_000.0, Some(&level), |_| {});
        assert!(near[0] > far[0], "near {} far {}", near[0], far[0]);
        // Banked right, the right of a row looks lower: warmer cloud.
        let banked = View {
            bank_deg: 30.0,
            ..level
        };
        let row = layer_scene(1.0, 20_000.0, Some(&banked), |_| {});
        assert!(row[7] > row[0], "right {} left {}", row[7], row[0]);
    }

    /// Inside cloud the layer is opaque at no range: every pixel is the
    /// air at the aircraft, whatever the scene had.
    #[test]
    fn inside_cloud_the_picture_is_the_air_at_the_aircraft() {
        let view = View {
            vfov_deg: 30.0,
            pitch_deg: 0.0,
            bank_deg: 0.0,
        };
        let inside = layer_scene(1.0, 1.0, Some(&view), |_| {});
        let env = Environment::from_wire(&crate::default_env());
        let air = RadianceLut::build(Band::Lwir).lookup(env.ambient_temp_c);
        assert!(
            inside.iter().all(|&v| (v - air).abs() < 1e-3),
            "{inside:?} {air}"
        );
    }

    /// The old behaviour is still there for a caller that asks for it.
    #[test]
    fn over_ground_tests_every_pixel() {
        let (scene, [sky, ground]) = composited(true);
        assert_ne!(scene[sky], 7.0);
        assert_ne!(scene[ground], 7.0);
    }
}
