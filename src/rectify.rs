//! MRZ region cropping, blackhat+Otsu stroke map, skew deskew, 2/3-line segmentation,
//! and 48x576 grayscale strip normalization.

use image::{imageops::FilterType, GrayImage, Luma, RgbImage};

pub const LINE_HEIGHT: u32 = 48;
pub const LINE_WIDTH: u32 = 576;

/// Crop detected MRZ box with slight margin, auto-rotate vertical crops, and convert to grayscale.
pub fn crop_mrz_gray(rgb: &RgbImage, bbox: [f32; 4]) -> GrayImage {
    let (w, h) = (rgb.width() as f32, rgb.height() as f32);
    let bw = (bbox[2] - bbox[0]).max(1.0);
    let bh = (bbox[3] - bbox[1]).max(1.0);
    let px = bw * 0.02;
    let py = bh * 0.08;

    let x1 = (bbox[0] - px).round().clamp(0.0, w - 1.0) as u32;
    let y1 = (bbox[1] - py).round().clamp(0.0, h - 1.0) as u32;
    let x2 = (bbox[2] + px).round().clamp(x1 as f32 + 1.0, w) as u32;
    let y2 = (bbox[3] + py).round().clamp(y1 as f32 + 1.0, h) as u32;

    let cw = (x2 - x1).max(1);
    let ch = (y2 - y1).max(1);
    let mut gray = GrayImage::new(cw, ch);
    for dy in 0..ch {
        for dx in 0..cw {
            let p = rgb.get_pixel(x1 + dx, y1 + dy);
            let lum = (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) as u8;
            gray.put_pixel(dx, dy, Luma([lum]));
        }
    }
    if gray.height() as f32 > gray.width() as f32 * 1.3 {
        image::imageops::rotate270(&gray)
    } else {
        gray
    }
}

/// Separable morphological closing (`dilate` then `erode`) for blackhat stroke extraction.
fn morph_1d_horiz(src: &[u8], w: usize, h: usize, radius: usize, is_max: bool) -> Vec<u8> {
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let lo = x.saturating_sub(radius);
            let hi = (x + radius + 1).min(w);
            let mut acc = src[row + lo];
            for xi in (lo + 1)..hi {
                let v = src[row + xi];
                acc = if is_max { acc.max(v) } else { acc.min(v) };
            }
            dst[row + x] = acc;
        }
    }
    dst
}

fn morph_1d_vert(src: &[u8], w: usize, h: usize, radius: usize, is_max: bool) -> Vec<u8> {
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        let lo = y.saturating_sub(radius);
        let hi = (y + radius + 1).min(h);
        for x in 0..w {
            let mut acc = src[lo * w + x];
            for yi in (lo + 1)..hi {
                let v = src[yi * w + x];
                acc = if is_max { acc.max(v) } else { acc.min(v) };
            }
            dst[y * w + x] = acc;
        }
    }
    dst
}

fn otsu_threshold(vals: &[u8]) -> u8 {
    let mut hist = [0u64; 256];
    for &v in vals {
        hist[v as usize] += 1;
    }
    let total = vals.len() as f64;
    let sum_all: f64 = hist.iter().enumerate().map(|(i, &c)| i as f64 * c as f64).sum();
    let (mut w_b, mut sum_b, mut best_var, mut best_t) = (0.0f64, 0.0f64, -1.0f64, 0u8);
    for (t, &count) in hist.iter().enumerate() {
        w_b += count as f64;
        if w_b == 0.0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f == 0.0 {
            break;
        }
        sum_b += t as f64 * count as f64;
        let m_b = sum_b / w_b;
        let m_f = (sum_all - sum_b) / w_f;
        let var_between = w_b * w_f * (m_b - m_f) * (m_b - m_f);
        if var_between > best_var {
            best_var = var_between;
            best_t = t as u8;
        }
    }
    best_t
}

/// Highlight dark MRZ character strokes via blackhat (`closing - gray`) + Otsu threshold.
fn compute_stroke_map(gray: &GrayImage) -> Vec<u8> {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    let rx = (w / 56).max(4).min(18);
    let ry = (h / 12).max(2).min(10);
    let raw = gray.as_raw();
    let d1 = morph_1d_horiz(raw, w, h, rx, true);
    let d2 = morph_1d_vert(&d1, w, h, ry, true);
    let e1 = morph_1d_horiz(&d2, w, h, rx, false);
    let closed = morph_1d_vert(&e1, w, h, ry, false);
    let blackhat: Vec<u8> = closed
        .iter()
        .zip(raw.iter())
        .map(|(&c, &g)| c.saturating_sub(g))
        .collect();
    let th = otsu_threshold(&blackhat).max(12);
    blackhat.into_iter().map(|v| if v > th { 1 } else { 0 }).collect()
}

/// Bilinear rotation around center to deskew slightly tilted MRZ crops.
fn rotate_gray_bilinear(gray: &GrayImage, angle_deg: f32) -> GrayImage {
    if angle_deg.abs() < 0.25 {
        return gray.clone();
    }
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    let rad = -angle_deg.to_radians();
    let (cos_a, sin_a) = (rad.cos(), rad.sin());
    let (cx, cy) = (w as f32 * 0.5, h as f32 * 0.5);
    let raw = gray.as_raw();
    let mut out = GrayImage::new(w as u32, h as u32);

    for y in 0..h {
        let dy = y as f32 - cy;
        for x in 0..w {
            let dx = x as f32 - cx;
            let sx = (dx * cos_a - dy * sin_a + cx).clamp(0.0, (w - 1) as f32);
            let sy = (dx * sin_a + dy * cos_a + cy).clamp(0.0, (h - 1) as f32);
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let v00 = raw[y0 * w + x0] as f32;
            let v10 = raw[y0 * w + x1] as f32;
            let v01 = raw[y1 * w + x0] as f32;
            let v11 = raw[y1 * w + x1] as f32;
            let val = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy)
                + (v01 * (1.0 - fx) + v11 * fx) * fy;
            out.put_pixel(x as u32, y as u32, Luma([val.round().clamp(0.0, 255.0) as u8]));
        }
    }
    out
}

/// Estimate fine skew angle (degrees) by maximizing horizontal stroke-projection variance.
pub fn deskew_gray(gray: &GrayImage) -> (GrayImage, f32) {
    let (w, h) = (gray.width(), gray.height());
    if w < 64 || h < 20 {
        return (gray.clone(), 0.0);
    }
    // Downscale for fast angle search (~360px wide).
    let scale = (360.0 / w as f32).min(1.0);
    let sw = ((w as f32 * scale).round() as u32).max(32);
    let sh = ((h as f32 * scale).round() as u32).max(16);
    let small = image::imageops::resize(gray, sw, sh, FilterType::Triangle);
    let strokes = compute_stroke_map(&small);
    let (sw_u, sh_u) = (sw as usize, sh as usize);

    let score_angle = |deg: f32| -> f32 {
        let rad = deg.to_radians();
        let (sin_a, cos_a) = (rad.sin(), rad.cos());
        let (cx, cy) = (sw_u as f32 * 0.5, sh_u as f32 * 0.5);
        let mut bins = vec![0.0f32; sh_u];
        for y in 0..sh_u {
            let dy = y as f32 - cy;
            let row = y * sw_u;
            for x in 0..sw_u {
                if strokes[row + x] != 0 {
                    let ry = (-(x as f32 - cx) * sin_a + dy * cos_a + cy).round() as isize;
                    if ry >= 0 && (ry as usize) < sh_u {
                        bins[ry as usize] += 1.0;
                    }
                }
            }
        }
        let mean = bins.iter().sum::<f32>() / (sh_u as f32);
        bins.iter().map(|&b| (b - mean) * (b - mean)).sum::<f32>()
    };

    let mut best_coarse = 0.0f32;
    let mut best_score = score_angle(0.0);
    let mut a = -12.0f32;
    while a <= 12.01 {
        let s = score_angle(a);
        if s > best_score {
            best_score = s;
            best_coarse = a;
        }
        a += 1.5;
    }

    let mut best_angle = best_coarse;
    let mut f = (best_coarse - 1.5).max(-12.0);
    let f_end = (best_coarse + 1.5).min(12.0);
    while f <= f_end + 0.01 {
        let s = score_angle(f);
        if s > best_score {
            best_score = s;
            best_angle = f;
        }
        f += 0.25;
    }

    if best_angle.abs() < 0.35 {
        return (gray.clone(), 0.0);
    }
    (rotate_gray_bilinear(gray, best_angle), best_angle)
}

/// Segment a deskewed MRZ grayscale crop into 2 (TD2/TD3) or 3 (TD1) line strips.
pub fn segment_lines(gray: &GrayImage, expected_lines: Option<usize>) -> Vec<GrayImage> {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    if h < 16 || w < 32 {
        return vec![gray.clone()];
    }

    let strokes = compute_stroke_map(gray);
    let mx = (w * 4 / 100).max(1);
    let span = (w - 2 * mx).max(1) as f32;
    let mut proj = vec![0.0f32; h];
    for y in 0..h {
        let row = y * w;
        let mut ink = 0u32;
        for x in mx..(w - mx) {
            ink += strokes[row + x] as u32;
        }
        proj[y] = ink as f32 / span;
    }

    let k = ((h as f32 * 0.07).round() as usize).max(3) | 1;
    let half = k / 2;
    let mut smooth = vec![0.0f32; h];
    for y in 0..h {
        let lo = y.saturating_sub(half);
        let hi = (y + half + 1).min(h);
        smooth[y] = proj[lo..hi].iter().sum::<f32>() / ((hi - lo) as f32);
    }

    let peak = smooth.iter().copied().fold(0.0f32, f32::max);
    if peak <= 1e-4 {
        return vec![gray.clone()];
    }

    let thresh = peak * 0.14;
    let first = smooth.iter().position(|&v| v >= thresh).unwrap_or(0);
    let last = smooth.iter().rposition(|&v| v >= thresh).unwrap_or(h - 1);
    let pad = ((h as f32 * 0.06).round() as usize).max(2);
    let y_top = first.saturating_sub(pad);
    let y_bot = (last + 1 + pad).min(h);
    let th = y_bot.saturating_sub(y_top);
    if th < 16 {
        return vec![gray.clone()];
    }

    let sub = &smooth[y_top..y_bot];
    let n_lines = expected_lines.unwrap_or_else(|| {
        let aspect = (w as f32) / (th as f32);
        if aspect > 6.6 {
            2
        } else {
            let mid_lo = th * 44 / 100;
            let mid_hi = (th * 56 / 100).max(mid_lo + 1);
            let mid_mean: f32 = sub[mid_lo..mid_hi].iter().sum::<f32>() / ((mid_hi - mid_lo) as f32);
            if mid_mean > peak * 0.36 { 3 } else { 2 }
        }
    });

    let slice_gray = |sy: usize, ey: usize| -> GrayImage {
        let sy_abs = (y_top + sy).min(h - 1);
        let ey_abs = (y_top + ey).min(h).max(sy_abs + 1);
        image::imageops::crop_imm(gray, 0, sy_abs as u32, w as u32, (ey_abs - sy_abs) as u32).to_image()
    };

    if n_lines == 3 {
        let v1_lo = (th * 20 / 100).max(1);
        let v1_hi = (th * 46 / 100).max(v1_lo + 1);
        let v2_lo = (th * 54 / 100).max(v1_hi + 1);
        let v2_hi = (th * 82 / 100).max(v2_lo + 1).min(th);
        let y1 = v1_lo + argmin(&sub[v1_lo..v1_hi]);
        let y2 = v2_lo + argmin(&sub[v2_lo..v2_hi]);
        let ov = ((th as f32 * 0.03).round() as usize).max(1);
        vec![
            slice_gray(0, (y1 + ov).min(th)),
            slice_gray(y1.saturating_sub(ov), (y2 + ov).min(th)),
            slice_gray(y2.saturating_sub(ov), th),
        ]
    } else {
        let v_lo = (th * 30 / 100).max(1);
        let v_hi = (th * 70 / 100).max(v_lo + 1).min(th);
        let ym = v_lo + argmin(&sub[v_lo..v_hi]);
        let ov = ((th as f32 * 0.04).round() as usize).max(1);
        vec![
            slice_gray(0, (ym + ov).min(th)),
            slice_gray(ym.saturating_sub(ov), th),
        ]
    }
}

fn argmin(slice: &[f32]) -> usize {
    slice
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Normalize a single grayscale line strip to `(48, 576)` float32 in `[-1, 1]`.
pub fn normalize_line_to_tensor(line: &GrayImage) -> Vec<f32> {
    let (w, h) = (line.width().max(1), line.height().max(1));
    let scale = (LINE_HEIGHT as f32) / (h as f32);
    let new_w = ((w as f32 * scale).round() as u32).max(1);

    let mut vals: Vec<u8> = line.as_raw().to_vec();
    vals.sort_unstable();
    let p_lo = vals[vals.len() * 2 / 100] as f32;
    let p_hi = (vals[vals.len() * 98 / 100] as f32).max(p_lo + 1.0);

    let mut enhanced = GrayImage::new(w, h);
    for (dst, &src) in enhanced.as_mut().iter_mut().zip(line.as_raw().iter()) {
        *dst = (((src as f32 - p_lo) / (p_hi - p_lo)).clamp(0.0, 1.0) * 255.0) as u8;
    }

    let resized = if new_w >= LINE_WIDTH {
        image::imageops::resize(&enhanced, LINE_WIDTH, LINE_HEIGHT, FilterType::Triangle)
    } else {
        let r = image::imageops::resize(&enhanced, new_w, LINE_HEIGHT, FilterType::CatmullRom);
        let mut padded = GrayImage::from_pixel(LINE_WIDTH, LINE_HEIGHT, Luma([245u8]));
        image::imageops::overlay(&mut padded, &r, 0, 0);
        padded
    };

    resized
        .as_raw()
        .iter()
        .map(|&v| (v as f32 / 255.0 - 0.5) / 0.5)
        .collect()
}
