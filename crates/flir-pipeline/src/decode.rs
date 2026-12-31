// Copyright (c) 2026 Infinity Simulations LLC.
// SPDX-License-Identifier: MIT

//! The stream's raw layer bytes → floats (moved from flir-live).

use std::sync::OnceLock;

use flir_sensor::par;

/// DXGI formats the nose colour layer arrives in.
pub const DXGI_R11G11B10_FLOAT: u32 = 26;
pub const DXGI_R16G16B16A16_FLOAT: u32 = 10;
/// The depth layer's format, R32_FLOAT.
pub const DXGI_R32_FLOAT: u32 = 41;

/// The cloud layers' format, R16_FLOAT.
pub const DXGI_R16_FLOAT: u32 = 54;

/// The stream's layer roles.
pub const ROLE_DEPTH: u32 = 0;
pub const ROLE_COLOR: u32 = 2;
/// The sim's cloud opacity, 0 clear to 1 opaque (R16_FLOAT).
pub const ROLE_CLOUD: u32 = 3;
/// Linear depth in metres with the cloud's range folded in (R16_FLOAT).
pub const ROLE_CLOUD_RANGE: u32 = 4;

/// A little-endian R32F layer, `w × h`.
pub fn depth_f32(w: usize, h: usize, bytes: &[u8]) -> Option<Vec<f32>> {
    let mut depth = Vec::new();
    depth_region(w, h, bytes, 0, 0, w, h, &mut depth).then_some(depth)
}

/// An HDR colour layer → linear RGB, `w × h × 3`. `None` for a format it
/// does not know or a short buffer.
pub fn linear_rgb(fmt: u32, w: usize, h: usize, bytes: &[u8]) -> Option<Vec<f32>> {
    let mut rgb = Vec::new();
    rgb_region(fmt, w, h, bytes, 0, 0, w, h, &mut rgb).then_some(rgb)
}

/// The `rw × rh` region at `(x0, y0)` of a little-endian R32F layer `w × h`,
/// into `out` (resized). False, with `out` untouched, for a short buffer or
/// a region outside the layer.
#[allow(clippy::too_many_arguments)]
pub fn depth_region(
    w: usize,
    h: usize,
    bytes: &[u8],
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    out: &mut Vec<f32>,
) -> bool {
    if w == 0 || rw == 0 || rh == 0 || bytes.len() < w * h * 4 || x0 + rw > w || y0 + rh > h {
        return false;
    }
    out.resize(rw * rh, 0.0);
    par::rows(out, rw, |y, row| {
        let at = ((y0 + y) * w + x0) * 4;
        let src = &bytes[at..at + rw * 4];
        for (o, c) in row.iter_mut().zip(src.chunks_exact(4)) {
            *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
    });
    true
}

/// The `rw × rh` region at `(x0, y0)` of an HDR colour layer `w × h` →
/// linear RGB, `rw × rh × 3`, into `out` (resized). False, with `out`
/// untouched, for a format it does not know, a short buffer or a region
/// outside the layer.
#[allow(clippy::too_many_arguments)]
pub fn rgb_region(
    fmt: u32,
    w: usize,
    h: usize,
    bytes: &[u8],
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    out: &mut Vec<f32>,
) -> bool {
    let stride = match fmt {
        DXGI_R11G11B10_FLOAT => 4,
        DXGI_R16G16B16A16_FLOAT => 8,
        _ => return false,
    };
    if w == 0 || rw == 0 || rh == 0 || bytes.len() < w * h * stride || x0 + rw > w || y0 + rh > h {
        return false;
    }
    let (t11, t10) = small_float_tables();
    out.resize(rw * rh * 3, 0.0);
    par::rows(out, rw * 3, |y, row| {
        let at = ((y0 + y) * w + x0) * stride;
        let src = &bytes[at..at + rw * stride];
        for (o, b) in row.chunks_exact_mut(3).zip(src.chunks_exact(stride)) {
            if stride == 4 {
                let u = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                o[0] = t11[(u & 0x7ff) as usize];
                o[1] = t11[((u >> 11) & 0x7ff) as usize];
                o[2] = t10[((u >> 22) & 0x3ff) as usize];
            } else {
                for (c, v) in o.iter_mut().enumerate() {
                    *v = half_to_f32(u16::from_le_bytes([b[c * 2], b[c * 2 + 1]]));
                }
            }
        }
    });
    true
}

/// The `rw × rh` region at `(x0, y0)` of a little-endian R16_FLOAT layer
/// `w × h`, into `out` (resized). False, with `out` untouched, for a short
/// buffer or a region outside the layer.
#[allow(clippy::too_many_arguments)]
pub fn half_region(
    w: usize,
    h: usize,
    bytes: &[u8],
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    out: &mut Vec<f32>,
) -> bool {
    if w == 0 || rw == 0 || rh == 0 || bytes.len() < w * h * 2 || x0 + rw > w || y0 + rh > h {
        return false;
    }
    let table = half_table();
    out.resize(rw * rh, 0.0);
    par::rows(out, rw, |y, row| {
        let at = ((y0 + y) * w + x0) * 2;
        let src = &bytes[at..at + rw * 2];
        for (o, c) in row.iter_mut().zip(src.chunks_exact(2)) {
            *o = table[usize::from(u16::from_le_bytes([c[0], c[1]]))];
        }
    });
    true
}

/// [`half_to_f32`] for every bit pattern: a pixel is one lookup.
fn half_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| (0..=u16::MAX).map(half_to_f32).collect())
}

/// [`f11`] and [`f10`] for every bit pattern: a colour pixel is three
/// lookups, not three `powi`.
fn small_float_tables() -> (&'static [f32; 2048], &'static [f32; 1024]) {
    type Tables = (Box<[f32; 2048]>, Box<[f32; 1024]>);
    static TABLES: OnceLock<Tables> = OnceLock::new();
    let (a, b) = TABLES.get_or_init(|| {
        let mut t11 = Box::new([0f32; 2048]);
        for (u, v) in t11.iter_mut().enumerate() {
            *v = f11(u as u32);
        }
        let mut t10 = Box::new([0f32; 1024]);
        for (u, v) in t10.iter_mut().enumerate() {
            *v = f10(u as u16);
        }
        (t11, t10)
    });
    (a, b)
}

/// 11-bit float (5-bit exp, 6-bit mantissa, no sign) → f32.
pub fn f11(u: u32) -> f32 {
    let e = (u >> 6) & 0x1f;
    let m = u & 0x3f;
    if e == 0 {
        m as f32 / 64.0 * 2f32.powi(-14)
    } else {
        (1.0 + m as f32 / 64.0) * 2f32.powi(e as i32 - 15)
    }
}

/// 10-bit float (5-bit exp, 5-bit mantissa, no sign) → f32.
pub fn f10(u: u16) -> f32 {
    let e = (u >> 5) & 0x1f;
    let m = u & 0x1f;
    if e == 0 {
        m as f32 / 32.0 * 2f32.powi(-14)
    } else {
        (1.0 + m as f32 / 32.0) * 2f32.powi(e as i32 - 15)
    }
}

/// IEEE half (16-bit, signed) → f32.
pub fn half_to_f32(h: u16) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x3ff;
    let v = if exp == 0 {
        (mant as f32 / 1024.0) * 2f32.powi(-14)
    } else if exp == 0x1f {
        if mant == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0 + mant as f32 / 1024.0) * 2f32.powi(exp as i32 - 15)
    };
    if sign == 1 { -v } else { v }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A half layer's region is those pixels of the whole layer.
    #[test]
    fn a_half_region_is_the_whole_layers_pixels() {
        let (w, h) = (5usize, 4usize);
        // 0.5, 1.0, 2.0, ... as halves: exponent 14 + i, mantissa 0.
        let bytes: Vec<u8> = (0..w * h)
            .flat_map(|i| (((14 + i as u16 % 8) << 10) | (i as u16 & 3)).to_le_bytes())
            .collect();
        let mut whole = Vec::new();
        assert!(half_region(w, h, &bytes, 0, 0, w, h, &mut whole));
        assert_eq!(whole[0], 0.5);
        assert_eq!(whole[1], half_to_f32((15 << 10) | 1));
        let mut part = Vec::new();
        assert!(half_region(w, h, &bytes, 1, 2, 3, 2, &mut part));
        assert_eq!(part, [&whole[11..14], &whole[16..19]].concat());
        assert!(!half_region(w, h, &bytes[..9], 0, 0, w, h, &mut part));
        assert!(!half_region(w, h, &bytes, 3, 0, 3, 1, &mut part));
    }

    #[test]
    fn small_floats_decode() {
        // 1.0 in each packing: exponent 15, mantissa 0.
        assert_eq!(f11(15 << 6), 1.0);
        assert_eq!(f10(15 << 5), 1.0);
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xbc00), -1.0);
    }

    /// A region is the same pixels the whole layer decodes to, for both
    /// colour packings and the depth.
    #[test]
    fn a_region_is_the_whole_layers_pixels() {
        let (w, h) = (9usize, 7usize);
        let bytes: Vec<u8> = (0..w * h * 8).map(|i| (i * 37 % 251) as u8).collect();
        let (x0, y0, rw, rh) = (2, 1, 5, 4);
        for (fmt, ch) in [(DXGI_R11G11B10_FLOAT, 4), (DXGI_R16G16B16A16_FLOAT, 8)] {
            let whole = linear_rgb(fmt, w, h, &bytes[..w * h * ch]).unwrap();
            let mut part = Vec::new();
            assert!(rgb_region(fmt, w, h, &bytes, x0, y0, rw, rh, &mut part));
            for y in 0..rh {
                for x in 0..rw {
                    let (a, b) = ((y * rw + x) * 3, ((y0 + y) * w + x0 + x) * 3);
                    // Bit patterns, so a NaN compares equal to itself.
                    assert_eq!(
                        part[a..a + 3]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        whole[b..b + 3]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
        let whole = depth_f32(w, h, &bytes).unwrap();
        let mut part = Vec::new();
        assert!(depth_region(w, h, &bytes, x0, y0, rw, rh, &mut part));
        for y in 0..rh {
            let b = (y0 + y) * w + x0;
            assert_eq!(
                part[y * rw..(y + 1) * rw]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                whole[b..b + rw]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }
        assert!(
            !depth_region(w, h, &bytes, 6, 0, 5, 4, &mut part),
            "outside"
        );
        assert!(!rgb_region(99, w, h, &bytes, 0, 0, 1, 1, &mut part));
    }

    #[test]
    fn short_buffers_are_refused() {
        assert!(depth_f32(4, 4, &[0; 10]).is_none());
        assert!(linear_rgb(DXGI_R11G11B10_FLOAT, 4, 4, &[0; 10]).is_none());
        assert!(linear_rgb(99, 1, 1, &[0; 16]).is_none());
    }
}
