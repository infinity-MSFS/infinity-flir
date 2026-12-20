// Copyright (c) 2026 Infinity Simulations LLC.
// SPDX-License-Identifier: MIT

//! CPU reference implementation of the sensor pipeline. The per-pixel stages
//! run row-parallel on std threads ([`par`]); the real-time path is the
//! HLSL. `flir-live` and the Infinity Manager run this on the streamed
//! frames.

use flir_types::Polarity;

use crate::{Sensor, palette_rgb, par};

/// A single-channel scene-radiance frame (row-major, `w*h`). Values are the
/// scene model's normalised in-band radiance, roughly centred on 1.0 for a
/// 15 °C blackbody but unbounded.
pub struct ScalarFrame {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

/// Output RGBA8 image.
pub struct RgbaFrame {
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<u8>,
}

/// Per-sensor persistent state (AGC smoothing, column FPN pattern, frame
/// counter, and the working buffers, kept so a frame allocates nothing).
/// Kept across frames by the caller.
pub struct SensorState {
    agc_lo: f32,
    agc_hi: f32,
    agc_init: bool,
    frame: u32,
    fpn_cols: Vec<f32>,
    /// The AGC-stretched frame.
    lin: Vec<f32>,
    /// Its horizontal box blur.
    tmp: Vec<f32>,
    /// `v.powf(gamma)` over `0..=1`, for the gamma it was built with.
    gamma_lut: (f32, Vec<f32>),
}

impl Default for SensorState {
    fn default() -> Self {
        SensorState {
            agc_lo: 0.0,
            agc_hi: 1.0,
            agc_init: false,
            frame: 0,
            fpn_cols: Vec::new(),
            lin: Vec::new(),
            tmp: Vec::new(),
            gamma_lut: (f32::NAN, Vec::new()),
        }
    }
}

/// Steps in the gamma table. The curve is read with linear interpolation,
/// whose error at this spacing is under a thousandth of an 8-bit level for
/// any gamma the look allows.
const GAMMA_STEPS: usize = 4096;

/// The detail pass's box-blur radius, pixels.
const DETAIL_RADIUS: usize = 6;

impl SensorState {
    pub fn reset(&mut self) {
        *self = SensorState::default();
    }

    /// Run the full pipeline to an RGBA picture. `sensor` holds the tunables.
    pub fn process(&mut self, src: &ScalarFrame, sensor: &Sensor) -> RgbaFrame {
        let pal = sensor.palette();
        let mut rgba = vec![0u8; src.w * src.h * 4];
        self.develop(src, sensor, 4, &mut rgba, |v, px| {
            let c = palette_rgb(pal, v);
            px[0] = to_u8(c[0]);
            px[1] = to_u8(c[1]);
            px[2] = to_u8(c[2]);
            px[3] = 255;
        });
        RgbaFrame {
            w: src.w,
            h: src.h,
            rgba,
        }
    }

    /// Run the full pipeline to one intensity byte per pixel, into `out`
    /// (resized to `w * h`): what [`process`](Self::process) draws, as a
    /// display that tints the picture itself wants it. With the GRAY palette
    /// that is the picture; with a coloured one the brightest channel stands
    /// in.
    pub fn process_gray(&mut self, src: &ScalarFrame, sensor: &Sensor, out: &mut Vec<u8>) {
        let pal = sensor.palette();
        out.clear();
        out.resize(src.w * src.h, 0);
        self.develop(src, sensor, 1, out, |v, px| {
            px[0] = match pal {
                flir_types::Palette::Gray => to_u8(v.clamp(0.0, 1.0)),
                _ => {
                    let c = palette_rgb(pal, v);
                    to_u8(c[0]).max(to_u8(c[1])).max(to_u8(c[2]))
                }
            };
        });
    }

    /// The pipeline, writing each pixel's final intensity through `put`
    /// into its `ch` bytes of `out`.
    fn develop(
        &mut self,
        src: &ScalarFrame,
        sensor: &Sensor,
        ch: usize,
        out: &mut [u8],
        put: impl Fn(f32, &mut [u8]) + Sync,
    ) {
        let p = &sensor.params;
        let (w, h) = (src.w, src.h);
        let n = w * h;
        if n == 0 || src.data.len() < n || out.len() < n * ch {
            return;
        }
        self.frame = self.frame.wrapping_add(1);

        // 1. AGC: percentile limits (smoothed) blended with plateau histogram EQ.
        let (lo, hi) = if p.agc != 0 {
            let (plo, phi) = percentile_limits(&src.data[..n], p.agc_clip);
            if !self.agc_init {
                self.agc_lo = plo;
                self.agc_hi = phi;
                self.agc_init = true;
            } else {
                let sp = p.agc_speed.clamp(0.02, 1.0); // temporal smoothing speed
                self.agc_lo += (plo - self.agc_lo) * sp;
                self.agc_hi += (phi - self.agc_hi) * sp;
            }
            (self.agc_lo, self.agc_hi)
        } else {
            // Manual: centre on `level`, width from `gain`.
            let c = p.level;
            let half = (1.0 / p.gain.max(1e-3)).max(1e-3);
            (c - half, c + half)
        };
        let span = (hi - lo).max(1e-4);

        // Linear-stretch each pixel, counting the plateau histogram of the
        // result in the same pass.
        let plateau = (p.agc != 0 && p.agc_plateau > 0.0).then_some(p.agc_plateau);
        self.lin.resize(n, 0.0);
        let lin = &mut self.lin[..n];
        let hists = par::row_bands(lin, w, |first, band| {
            let mut hist = [0u32; CDF_BINS];
            for (o, &v) in band.iter_mut().zip(&src.data[first * w..]) {
                *o = ((v - lo) / span).clamp(0.0, 1.0);
                if plateau.is_some() {
                    hist[(o.clamp(0.0, 1.0) * (CDF_BINS - 1) as f32) as usize] += 1;
                }
            }
            hist
        });
        let cdf = plateau.map(|blend| (plateau_cdf(merge(hists), n, 0.02), blend));

        // 2. The plateau blend, and the base/detail split's horizontal box
        // blur of the blended row (the vertical half is in the last pass).
        let detail = p.detail != 0;
        if detail {
            self.tmp.resize(n, 0.0);
        }
        if cdf.is_some() || detail {
            let r = DETAIL_RADIUS as isize;
            let inv = 1.0 / (2 * r + 1) as f32;
            // Both buffers are walked a row at a time by the same band.
            let mut none = [];
            let tmp: &mut [f32] = if detail {
                &mut self.tmp[..n]
            } else {
                &mut none
            };
            let blur = SharedRows::new(tmp, w);
            par::rows(lin, w, |y, row| {
                if let Some((cdf, blend)) = &cdf {
                    for o in row.iter_mut() {
                        *o += (cdf.lookup(*o) - *o) * blend;
                    }
                }
                if detail {
                    // SAFETY: `rows` hands each row index to exactly one
                    // call, so no two calls take the same row of `tmp`.
                    let out = unsafe { blur.row(y) };
                    let s = &*row;
                    let at = |x: isize| s[x.clamp(0, w as isize - 1) as usize];
                    let mut acc: f32 = (-r..=r).map(at).sum();
                    for (x, o) in out.iter_mut().enumerate() {
                        let x = x as isize;
                        *o = acc * inv;
                        acc += at(x + r + 1) - at(x - r);
                    }
                }
            });
        }
        if p.column_fpn != 0 && self.fpn_cols.len() != w {
            self.fpn_cols = (0..w)
                .map(|x| (hash(x as u32 ^ 0x9e37) - 0.5) * 0.02)
                .collect();
        }

        // 3-5. Detail, gamma, brightness, FPN, noise, vignette, polarity and
        // palette, fused into one pass per pixel (the same order as the
        // stages they replace).
        let lin = &self.lin[..n];
        let tmp = &self.tmp;
        let detail = detail.then_some(1.0 + p.detail_gain);
        let gamma = ((p.gamma - 1.0).abs() > 1e-3).then(|| p.gamma.max(1e-3));
        if let Some(g) = gamma
            && (self.gamma_lut.0 != g || self.gamma_lut.1.len() != GAMMA_STEPS + 2)
        {
            // One past the end, so the top of the range interpolates too.
            let table = (0..GAMMA_STEPS + 2)
                .map(|i| (i.min(GAMMA_STEPS) as f32 / GAMMA_STEPS as f32).powf(g))
                .collect();
            self.gamma_lut = (g, table);
        }
        let gamma = gamma.map(|_| &self.gamma_lut.1[..]);
        let brightness = ((p.brightness - 1.0).abs() > 1e-3).then(|| p.brightness.max(0.0));
        let fpn = (p.column_fpn != 0).then_some(&self.fpn_cols);
        let noise = (p.noise != 0 && p.noise_sigma != 0.0)
            .then_some((p.noise_sigma, self.frame.wrapping_mul(2654435761)));
        // Vignette (always on, subtle).
        let (cx, cy) = (w as f32 * 0.5, h as f32 * 0.5);
        let maxr2 = cx * cx + cy * cy;
        let invert = sensor.polarity() == Polarity::BlackHot;
        let put = &put;
        par::row_bands(&mut out[..n * ch], w * ch, |first, band| {
            // The row's base: the vertical half of the box blur.
            let mut base = vec![0f32; if detail.is_some() { w } else { 0 }];
            let r = DETAIL_RADIUS as isize;
            let inv = 1.0 / (2 * r + 1) as f32;
            for (i, out) in band.chunks_exact_mut(w * ch).enumerate() {
                let y = first + i;
                if detail.is_some() {
                    base.fill(0.0);
                    for dy in -r..=r {
                        let sy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                        for (o, &v) in base.iter_mut().zip(&tmp[sy * w..(sy + 1) * w]) {
                            *o += v;
                        }
                    }
                    for o in &mut base {
                        *o *= inv;
                    }
                }
                let dy = y as f32 - cy;
                for (x, px) in out.chunks_exact_mut(ch).enumerate() {
                    let i = y * w + x;
                    let mut v = lin[i];
                    if let Some(k) = detail {
                        v = (base[x] + (v - base[x]) * k).clamp(0.0, 1.0);
                    }
                    if let Some(table) = gamma {
                        // `v` is in 0..=1 here (clamped by the stretch and
                        // the detail), so the index is inside the table.
                        let f = v.clamp(0.0, 1.0) * GAMMA_STEPS as f32;
                        let b = f as usize;
                        let frac = f - b as f32;
                        v = table[b] + (table[b + 1] - table[b]) * frac;
                    }
                    if let Some(b) = brightness {
                        v = (v * b).clamp(0.0, 1.0);
                    }
                    if let Some(cols) = fpn {
                        v = (v + cols[x]).clamp(0.0, 1.0);
                    }
                    if let Some((sigma, seed)) = noise {
                        let g = hash(i as u32 ^ seed) - 0.5;
                        v = (v + g * 2.0 * sigma).clamp(0.0, 1.0);
                    }
                    let dx = x as f32 - cx;
                    v *= 1.0 - 0.18 * ((dx * dx + dy * dy) / maxr2);

                    let mut v = v.clamp(0.0, 1.0);
                    if invert {
                        v = 1.0 - v;
                    }
                    put(v, px);
                }
            }
        });
    }
}

/// A buffer of rows that several threads write, each its own rows.
struct SharedRows<T> {
    ptr: *mut T,
    len: usize,
    row_len: usize,
}

// SAFETY: the pointer is to a `&mut [T]` this struct was made from and does
// not outlive; `row`'s contract keeps the rows the threads take disjoint.
unsafe impl<T: Send> Sync for SharedRows<T> {}

impl<T> SharedRows<T> {
    fn new(data: &mut [T], row_len: usize) -> Self {
        SharedRows {
            ptr: data.as_mut_ptr(),
            len: data.len(),
            row_len,
        }
    }

    /// Row `y`.
    ///
    /// # Safety
    ///
    /// No two live results may be the same row, and none may outlive the
    /// slice this was made from.
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, y: usize) -> &mut [T] {
        let start = y * self.row_len;
        assert!(start + self.row_len <= self.len, "row {y} out of range");
        // SAFETY: in bounds (asserted); exclusive by the caller's contract.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), self.row_len) }
    }
}

fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Low/high limits at `clip` and `1-clip` percentiles, via a 1024-bin histogram.
fn percentile_limits(data: &[f32], clip: f32) -> (f32, f32) {
    let (lo, hi) = par::bands(data, |band| {
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for &v in band {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        (lo, hi)
    })
    .into_iter()
    .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), (c, d)| {
        (a.min(c), b.max(d))
    });
    if !lo.is_finite() || hi <= lo {
        return (0.0, 1.0);
    }
    const BINS: usize = 1024;
    let span = hi - lo;
    let hist = merge(par::bands(data, |band| {
        let mut hist = [0u32; BINS];
        for &v in band {
            if v.is_finite() {
                let b = (((v - lo) / span) * (BINS - 1) as f32) as usize;
                hist[b.min(BINS - 1)] += 1;
            }
        }
        hist
    }));
    let total: u32 = hist.iter().sum();
    let clip = clip.clamp(0.0, 0.49);
    let want_lo = (total as f32 * clip) as u32;
    let want_hi = (total as f32 * (1.0 - clip)) as u32;
    let (mut acc, mut blo, mut bhi) = (0u32, 0usize, BINS - 1);
    for (i, &c) in hist.iter().enumerate() {
        if acc <= want_lo {
            blo = i;
        }
        if acc <= want_hi {
            bhi = i;
        }
        acc += c;
    }
    let to_v = |b: usize| lo + span * b as f32 / (BINS - 1) as f32;
    (to_v(blo), to_v(bhi.max(blo + 1)))
}

/// Plateau histogram equalization's mapping, from the stretched frame's
/// histogram over `n` pixels: a CDF with each bin's contribution clipped to
/// a plateau so large uniform regions do not dominate the mapping.
fn plateau_cdf(hist: [u32; CDF_BINS], n: usize, plateau: f32) -> Cdf {
    let cap = (n as f32 * plateau).max(1.0) as u32;
    let mut cdf = [0.0f32; CDF_BINS];
    let mut acc = 0.0f32;
    let mut total = 0.0f32;
    for &c in &hist {
        total += c.min(cap) as f32;
    }
    let total = total.max(1.0);
    for i in 0..CDF_BINS {
        acc += hist[i].min(cap) as f32;
        cdf[i] = acc / total;
    }
    Cdf(cdf)
}

const CDF_BINS: usize = 256;

/// Sums per-band histograms.
fn merge<const N: usize>(bands: Vec<[u32; N]>) -> [u32; N] {
    let mut total = [0u32; N];
    for band in bands {
        for (t, c) in total.iter_mut().zip(band) {
            *t += c;
        }
    }
    total
}

struct Cdf([f32; CDF_BINS]);

impl Cdf {
    /// Linearly interpolated between adjacent bins. A nearest-bin lookup
    /// quantizes the output to the bin count, which posterizes smooth
    /// gradients into visible bands (worst at high plateau blend);
    /// interpolation keeps the mapping continuous.
    fn lookup(&self, v: f32) -> f32 {
        let f = v.clamp(0.0, 1.0) * (CDF_BINS - 1) as f32;
        let b = f.floor() as usize;
        let frac = f - b as f32;
        let c0 = self.0[b];
        let c1 = self.0[(b + 1).min(CDF_BINS - 1)];
        c0 + (c1 - c0) * frac
    }
}

#[inline]
fn hash(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x as f32) / (u32::MAX as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(w: usize, h: usize) -> ScalarFrame {
        let data = (0..w * h).map(|i| (i % w) as f32 / w as f32).collect();
        ScalarFrame { w, h, data }
    }

    #[test]
    fn agc_stretches_to_full_range() {
        // A low-contrast input (0.4..0.6) should fill the output range.
        let w = 64;
        let h = 8;
        let data: Vec<f32> = (0..w * h)
            .map(|i| 0.4 + 0.2 * (i % w) as f32 / w as f32)
            .collect();
        let src = ScalarFrame { w, h, data };
        let mut st = SensorState::default();
        let mut params = flir_types::SensorParams::default();
        params.detail = 0;
        params.noise = 0;
        params.column_fpn = 0;
        let out = st.process(&src, &Sensor::new(params));
        let maxg = out.rgba.chunks(4).map(|p| p[1]).max().unwrap();
        let ming = out.rgba.chunks(4).map(|p| p[1]).min().unwrap();
        assert!(maxg > 200, "max green {maxg}");
        assert!(ming < 80, "min green {ming}");
    }

    #[test]
    fn black_hot_inverts() {
        let src = ramp(64, 4);
        let mut params = flir_types::SensorParams::default();
        params.agc = 0;
        params.gain = 1.0;
        params.level = 0.5;
        params.detail = 0;
        params.noise = 0;
        params.column_fpn = 0;
        params.palette_u8 = flir_types::Palette::Gray as u8;
        let mut a = SensorState::default();
        let white = a.process(&src, &Sensor::new(params));
        params.polarity_u8 = Polarity::BlackHot as u8;
        let mut b = SensorState::default();
        let black = b.process(&src, &Sensor::new(params));
        // Right edge is hottest: white-hot bright, black-hot dark.
        let idx = (63 * 4) as usize;
        assert!(white.rgba[idx] > black.rgba[idx]);
    }
}
