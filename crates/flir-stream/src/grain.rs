// Copyright (c) 2026 Infinity Simulations LLC.
// SPDX-License-Identifier: MIT

//! The sensor's temporal noise, added where the picture is shown.
//!
//! Noise baked into the picture is most of what a frame costs to send: it
//! does not compress, and it is different in every frame, so nothing can be
//! predicted from the last one (Dec 2026, a 512² frame at the HUD's look:
//! 78 KB with ±4 levels of noise against 30 KB without, and 2 KB against
//! 69 KB parked). So the event stream ([`crate::event`]) carries the picture
//! clean and names the noise's strength ([`Piece::grain`](crate::Piece::grain)),
//! and both ends make the same grain from this module: the gauge as it
//! tints, the manager for its own preview and for a gauge on the older
//! stream.
//!
//! The grain is matched to what the sensor model's noise looks like once the
//! picture has been resampled to the display (measured on `flir-pipeline`'s
//! output: a standard deviation of 0.27 of the model's `noise_sigma`, a
//! correlation of 0.39 between neighbours): a tile of blurred white noise,
//! laid over the picture at an offset that changes with every frame.

/// The tile's side, pixels. A power of two.
const TILE: usize = 256;
/// Table units per gray level.
const UNITS: i32 = 8;
/// [`Grain::strength`] units per gray level.
pub const STRENGTH_PER_LEVEL: f32 = 64.0;
/// The grain's standard deviation, in gray levels, per unit of the sensor
/// model's `noise_sigma` (which is a uniform ±sigma of full scale before the
/// picture is resampled to the display).
const LEVELS_PER_SIGMA: f32 = 0.27 * 255.0;
/// The blur kernel's outer weight, `[a, 1 - 2a, a]` on each axis: gives the
/// measured 0.39 correlation between neighbours.
const BLUR: f32 = 0.15;

/// [`Grain::strength`] for a sensor `noise_sigma`. 0 for none (or a
/// non-finite one).
pub fn strength_for_sigma(noise_sigma: f32) -> u16 {
    if !noise_sigma.is_finite() || noise_sigma <= 0.0 {
        return 0;
    }
    let s = noise_sigma.min(1.0) * LEVELS_PER_SIGMA * STRENGTH_PER_LEVEL;
    s.round() as u16
}

/// The grain at one strength.
#[derive(Debug, Clone, Default)]
pub struct Grain {
    strength: u16,
    /// `TILE × TILE` noise, in 1/[`UNITS`] gray levels. Empty for none.
    tile: Vec<i8>,
}

/// The grain over one row of one frame.
#[derive(Debug, Clone, Copy)]
pub struct GrainRow<'a> {
    row: &'a [i8],
    shift: usize,
}

impl GrainRow<'_> {
    /// `gray` at column `x`, with its grain.
    #[inline]
    pub fn add(&self, x: usize, gray: u8) -> u8 {
        let n = i32::from(self.row[(x + self.shift) & (TILE - 1)]);
        let v = (i32::from(gray) * UNITS + n + UNITS / 2) >> 3;
        v.clamp(0, 255) as u8
    }
}

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

impl Grain {
    pub fn new(strength: u16) -> Grain {
        let mut g = Grain::default();
        g.set(strength);
        g
    }

    /// The standard deviation, in 1/[`STRENGTH_PER_LEVEL`] gray levels. 0 is
    /// no grain.
    pub fn strength(&self) -> u16 {
        self.strength
    }

    pub fn is_on(&self) -> bool {
        !self.tile.is_empty()
    }

    /// Change the strength, remaking the tile only if it differs.
    pub fn set(&mut self, strength: u16) {
        if strength == self.strength && (strength == 0) == self.tile.is_empty() {
            return;
        }
        self.strength = strength;
        self.tile.clear();
        if strength == 0 {
            return;
        }
        // White noise, uniform in -1..1, blurred on the torus on each axis.
        let white: Vec<f32> = (0..TILE * TILE)
            .map(|i| hash(i as u32 ^ 0x5eed_f11e) as f32 / (u32::MAX as f32) * 2.0 - 1.0)
            .collect();
        let at = |v: &[f32], x: usize, y: usize| v[(y & (TILE - 1)) * TILE + (x & (TILE - 1))];
        let mid = 1.0 - 2.0 * BLUR;
        let across: Vec<f32> = (0..TILE * TILE)
            .map(|i| {
                let (x, y) = (i % TILE, i / TILE);
                BLUR * at(&white, x + TILE - 1, y)
                    + mid * at(&white, x, y)
                    + BLUR * at(&white, x + 1, y)
            })
            .collect();
        // A uniform -1..1 has a variance of 1/3, and each blur scales the
        // deviation by the kernel's root sum of squares.
        let kernel = (2.0 * BLUR * BLUR + mid * mid).sqrt();
        let unit_std = (1.0f32 / 3.0).sqrt() * kernel * kernel;
        let scale = f32::from(strength) / STRENGTH_PER_LEVEL * UNITS as f32 / unit_std;
        self.tile.extend((0..TILE * TILE).map(|i| {
            let (x, y) = (i % TILE, i / TILE);
            let v = BLUR * at(&across, x, y + TILE - 1)
                + mid * at(&across, x, y)
                + BLUR * at(&across, x, y + 1);
            // Finite by construction; the casts saturate.
            let n = (v * scale).round() as i32;
            // Exactly half a level always rounds up when it is added, which
            // would brighten the picture by a sixteenth of a level: move
            // those entries off the half, alternately each way.
            let n = if n.rem_euclid(UNITS) == UNITS / 2 {
                n + if (x + y) % 2 == 0 { 1 } else { -1 }
            } else {
                n
            };
            n.clamp(-127, 127) as i8
        }));
    }

    /// The grain over row `y` of frame `seq`. `None` with no grain.
    #[inline]
    pub fn row(&self, seq: u64, y: usize) -> Option<GrainRow<'_>> {
        if self.tile.is_empty() {
            return None;
        }
        let h = hash(seq as u32 ^ (seq >> 32) as u32);
        let (shift, down) = (h as usize & (TILE - 1), (h >> 8) as usize & (TILE - 1));
        let start = ((y + down) & (TILE - 1)) * TILE;
        Some(GrainRow {
            row: self.tile.get(start..start + TILE)?,
            shift,
        })
    }

    /// Adds frame `seq`'s grain to a `w`-wide gray picture, in place.
    pub fn bake(&self, seq: u64, w: usize, data: &mut [u8]) {
        if w == 0 {
            return;
        }
        for (y, row) in data.chunks_mut(w).enumerate() {
            let Some(grain) = self.row(seq, y) else {
                return;
            };
            for (x, v) in row.iter_mut().enumerate() {
                *v = grain.add(x, *v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(g: &Grain, seq: u64) -> (f64, f64, f64) {
        // Mid-gray, so nothing clips.
        let (w, h) = (512usize, 512usize);
        let mut pic = vec![128u8; w * h];
        g.bake(seq, w, &mut pic);
        let e: Vec<f64> = pic.iter().map(|&v| f64::from(v) - 128.0).collect();
        let n = e.len() as f64;
        let mean = e.iter().sum::<f64>() / n;
        let var = e.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        let lag: f64 = e
            .chunks(w)
            .flat_map(|r| r.windows(2).map(|p| (p[0] - mean) * (p[1] - mean)))
            .sum::<f64>()
            / (n - h as f64);
        (mean, var.sqrt(), lag / var)
    }

    /// The numbers the grain was matched to, on `flir-pipeline`'s output at
    /// the HUD's `noise_sigma` of 0.016: 1.19 levels of deviation (0.27 of
    /// sigma, plus the rounding to whole levels) and 0.39 between
    /// neighbours.
    #[test]
    fn the_grain_matches_the_sensor_models_noise_at_the_display() {
        let g = Grain::new(strength_for_sigma(0.016));
        assert_eq!(g.strength(), 71, "1.10 levels");
        let (mean, std, lag) = stats(&g, 7);
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!((1.05..1.30).contains(&std), "std {std}");
        assert!((0.30..0.48).contains(&lag), "neighbour correlation {lag}");
    }

    #[test]
    fn strength_scales_the_deviation_and_none_is_none() {
        let (_, weak, _) = stats(&Grain::new(strength_for_sigma(0.008)), 1);
        let (_, strong, _) = stats(&Grain::new(strength_for_sigma(0.03)), 1);
        assert!((1.8..2.4).contains(&strong), "{strong}");
        assert!(weak < strong * 0.45, "{weak} against {strong}");
        let none = Grain::new(0);
        assert!(!none.is_on() && none.row(1, 0).is_none());
        let mut pic = vec![9u8; 64];
        none.bake(3, 8, &mut pic);
        assert!(pic.iter().all(|v| *v == 9));
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(strength_for_sigma(bad), 0, "{bad}");
        }
    }

    /// Both ends make the same grain for a frame, and a different one for
    /// the next: it is noise in time, not a fixed pattern.
    #[test]
    fn a_frames_grain_is_repeatable_and_the_next_frames_differs() {
        let g = Grain::new(64);
        let pic = |seq| {
            let mut p = vec![100u8; 64 * 64];
            g.bake(seq, 64, &mut p);
            p
        };
        assert_eq!(pic(41), pic(41));
        assert_ne!(pic(41), pic(42));
        // By row, as the gauge reads it, is the same thing.
        let baked = pic(41);
        for y in [0usize, 13, 63] {
            let row = g.row(41, y).unwrap();
            for x in 0..64 {
                assert_eq!(row.add(x, 100), baked[y * 64 + x]);
            }
        }
    }

    #[test]
    fn grain_clips_at_black_and_white_and_changing_strength_remakes_it() {
        let mut g = Grain::new(200);
        let (mut black, mut white) = (vec![0u8; 4096], vec![255u8; 4096]);
        g.bake(1, 64, &mut black);
        g.bake(1, 64, &mut white);
        assert!(black.iter().any(|v| *v > 0) && white.iter().any(|v| *v < 255));
        g.set(0);
        assert!(!g.is_on());
        g.set(200);
        let mut again = vec![0u8; 4096];
        g.bake(1, 64, &mut again);
        assert_eq!(again, black);
    }
}
