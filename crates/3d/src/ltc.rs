//! Linearly transformed cosines (Heitz, Dupuy, Hill and Neubelt, 2016), which a rectangular
//! light's highlight is integrated with: for each view and roughness, the matrix that turns the
//! lobe of the scene shader's lights, GGX with height-correlated Smith visibility, into a clamped
//! cosine, whose integral over a polygon has a closed form, with how much light the lobe
//! reflects. They are fitted and integrated ahead of time by `regenerate_ltc_table`, from scratch,
//! and kept as 24 KB of floats: half floats would halve that, but tilt the narrow lobes of smooth
//! surfaces by as much as their width.

/// Cells of [`ltc_table`] along each axis.
pub const LTC_TABLE_SIZE: usize = 32;

/// Floats each cell of `ltc.bin` holds.
const CELL_FLOATS: usize = 6;

/// For a roughness of `j / (LTC_TABLE_SIZE - 1)` and a view at `n·v` of
/// `1 - (i / (LTC_TABLE_SIZE - 1))²`, two rows from `2 * (j * LTC_TABLE_SIZE + i)`. The first
/// holds the entries of the inverse matrix in the frame whose X is towards the view and Z the
/// normal, scaled so its middle entry is 1, as columns `(x, 0, y)`, `(0, 1, 0)` and `(z, 0, w)`.
/// The second holds the lobe's integral without Fresnel, then the part of it Schlick's Fresnel
/// keeps from `1 - f0`, so that a surface reflects `f0 * x + (1 - f0) * y` of light from all
/// around, then zeros.
pub fn ltc_table() -> Vec<[f32; 4]> {
    let bytes = include_bytes!("ltc.bin");
    assert_eq!(
        bytes.len(),
        LTC_TABLE_SIZE * LTC_TABLE_SIZE * CELL_FLOATS * 4
    );
    let floats: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    floats
        .as_chunks::<CELL_FLOATS>()
        .0
        .iter()
        .flat_map(|cell| {
            [
                [cell[0], cell[1], cell[2], cell[3]],
                [cell[4], cell[5], 0.0, 0.0],
            ]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{DMat3, DVec3};
    use std::f64::consts::PI;

    /// Samples along each axis of the fit's integrals, for each of the two distributions.
    const SAMPLES: usize = 32;
    /// The scene shader clamps roughness to at least 0.03.
    const MIN_ALPHA: f64 = 0.03 * 0.03;

    /// The lobe at `l` of a surface of roughness squared `alpha` viewed from `v`, without Fresnel
    /// and times `n·l`, with the density of `l` when it is sampled by the GGX distribution of
    /// normals.
    fn lobe(v: DVec3, l: DVec3, alpha: f64) -> (f64, f64) {
        let h = (v + l).normalize_or_zero();
        if h.z <= 0.0 {
            return (0.0, 0.0);
        }
        let a2 = alpha * alpha;
        let t = h.z * h.z * (a2 - 1.0) + 1.0;
        let d = a2 / (PI * t * t);
        let pdf = (d * h.z / (4.0 * v.dot(h))).abs();
        if l.z <= 0.0 {
            return (0.0, pdf);
        }
        let visibility = 0.5
            / (l.z * (v.z * v.z * (1.0 - a2) + a2).sqrt()
                + v.z * (l.z * l.z * (1.0 - a2) + a2).sqrt());
        (d * visibility * l.z, pdf)
    }

    /// A direction sampled by the GGX distribution of normals, reflecting `v`.
    fn sample_lobe(v: DVec3, alpha: f64, u1: f64, u2: f64) -> DVec3 {
        let phi = 2.0 * PI * u1;
        let r = alpha * (u2 / (1.0 - u2)).sqrt();
        let h = DVec3::new(r * phi.cos(), r * phi.sin(), 1.0).normalize();
        2.0 * h.dot(v) * h - v
    }

    fn grid() -> impl Iterator<Item = (f64, f64)> {
        (0..SAMPLES * SAMPLES).map(|i| {
            let at = |k: usize| (k as f64 + 0.5) / SAMPLES as f64;
            (at(i % SAMPLES), at(i / SAMPLES))
        })
    }

    /// A clamped cosine moved by `m`, scaled to the lobe's integral `magnitude`.
    struct Ltc {
        m: DMat3,
        inverse: DMat3,
        det: f64,
        magnitude: f64,
    }

    impl Ltc {
        fn new(m: DMat3, magnitude: f64) -> Self {
            Self {
                m,
                inverse: m.inverse(),
                det: m.determinant().abs(),
                magnitude,
            }
        }

        /// From the fit's parameters: `frame` times a matrix scaling X and Y and shearing X and Z
        /// by each other.
        fn of(frame: DMat3, [m11, m22, m13, m31]: [f64; 4], magnitude: f64) -> Self {
            let scale = DMat3::from_cols(
                DVec3::new(m11.max(1e-7), 0.0, m31),
                DVec3::new(0.0, m22.max(1e-7), 0.0),
                DVec3::new(m13, 0.0, 1.0),
            );
            Self::new(frame * scale, magnitude)
        }

        fn eval(&self, l: DVec3) -> f64 {
            let original = (self.inverse * l).normalize();
            let stretch = (self.m * original).length();
            self.magnitude * original.z.max(0.0) / PI * stretch.powi(3) / self.det
        }

        fn sample(&self, u1: f64, u2: f64) -> DVec3 {
            let (cos, sin) = (u1.sqrt(), (1.0 - u1).sqrt());
            let phi = 2.0 * PI * u2;
            (self.m * DVec3::new(sin * phi.cos(), sin * phi.sin(), cos)).normalize()
        }
    }

    /// The integral of `|lobe - ltc|^power`, sampling both and weighting by the balance heuristic.
    fn difference(ltc: &Ltc, v: DVec3, alpha: f64, power: i32) -> f64 {
        let mut sum = 0.0;
        for (u1, u2) in grid() {
            for l in [ltc.sample(u1, u2), sample_lobe(v, alpha, u1, u2)] {
                let (value, pdf) = lobe(v, l, alpha);
                let fitted = ltc.eval(l);
                let density = pdf + fitted / ltc.magnitude;
                if density > 0.0 {
                    sum += (value - fitted).abs().powi(power) / density;
                }
            }
        }
        sum / (SAMPLES * SAMPLES) as f64
    }

    /// The lobe's integral, the part of it Schlick's Fresnel keeps from `1 - f0`, and its mean
    /// direction turned into the plane of the view, from four times the fit's samples.
    fn moments(v: DVec3, alpha: f64) -> (f64, f64, DVec3) {
        let side = SAMPLES * 4;
        let (mut magnitude, mut fresnel, mut direction) = (0.0, 0.0, DVec3::ZERO);
        for i in 0..side * side {
            let at = |k: usize| (k as f64 + 0.5) / side as f64;
            let l = sample_lobe(v, alpha, at(i % side), at(i / side));
            let (value, pdf) = lobe(v, l, alpha);
            if pdf > 0.0 {
                let weight = value / pdf;
                let v_dot_h = v.dot((v + l).normalize()).max(0.0);
                magnitude += weight;
                fresnel += weight * (1.0 - v_dot_h).powi(5);
                direction += l * weight;
            }
        }
        direction.y = 0.0;
        let count = (side * side) as f64;
        (magnitude / count, fresnel / count, direction.normalize())
    }

    fn nelder_mead<const N: usize>(start: [f64; N], f: impl Fn([f64; N]) -> f64) -> [f64; N] {
        let mut simplex: Vec<([f64; N], f64)> = (0..=N)
            .map(|i| {
                let mut point = start;
                if i > 0 {
                    point[i - 1] += 0.05;
                }
                (point, f(point))
            })
            .collect();
        let towards =
            |a: [f64; N], b: [f64; N], t: f64| std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t);
        for _ in 0..200 {
            simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
            if simplex[N].1 - simplex[0].1 < 1e-5 * simplex[0].1 {
                break;
            }
            let centre: [f64; N] = std::array::from_fn(|k| {
                simplex[..N].iter().map(|p| p.0[k]).sum::<f64>() / N as f64
            });
            let worst = simplex[N];
            let reflected = towards(centre, worst.0, -1.0);
            let r = f(reflected);
            if r < simplex[0].1 {
                let expanded = towards(centre, worst.0, -2.0);
                let e = f(expanded);
                simplex[N] = if e < r { (expanded, e) } else { (reflected, r) };
            } else if r < simplex[N - 1].1 {
                simplex[N] = (reflected, r);
            } else {
                let contracted = towards(centre, worst.0, 0.5);
                let c = f(contracted);
                if c < worst.1 {
                    simplex[N] = (contracted, c);
                } else {
                    let best = simplex[0].0;
                    for point in &mut simplex[1..] {
                        point.0 = towards(best, point.0, 0.5);
                        point.1 = f(point.0);
                    }
                }
            }
        }
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        simplex[0].0
    }

    /// Writes `ltc.bin` and prints how far the fitted lobes, as stored, stray from the BRDF's:
    /// the integral of their difference over the BRDF's. Run `cargo test --release -p
    /// lumen-engine-3d regenerate_ltc_table -- --ignored --nocapture` after changing the BRDF.
    /// The fit follows Heitz's, from rough to smooth and each view starting from the last, with a
    /// shear of Z by X as well, which cuts the mean error by 40%.
    #[test]
    #[ignore = "writes the committed LTC table"]
    fn regenerate_ltc_table() {
        let n = LTC_TABLE_SIZE;
        let mut params = vec![[0.0; 4]; n * n];
        let mut errors = Vec::new();
        let mut cells = vec![[0.0f32; CELL_FLOATS]; n * n];
        for a in (0..n).rev() {
            let roughness = a as f64 / (n - 1) as f64;
            let alpha = (roughness * roughness).max(MIN_ALPHA);
            for t in 0..n {
                let x = t as f64 / (n - 1) as f64;
                let theta = (1.0 - x * x).acos().min(1.57);
                let v = DVec3::new(theta.sin(), 0.0, theta.cos());
                let (magnitude, fresnel, mean) = moments(v, alpha);
                // Straight on, the lobe is round, and only its width is fitted.
                let (frame, start, round) = match t {
                    0 if a == n - 1 => (DMat3::IDENTITY, [1.0, 1.0, 0.0, 0.0], true),
                    0 => {
                        let rougher = params[(a + 1) * n];
                        (DMat3::IDENTITY, [rougher[0], rougher[1], 0.0, 0.0], true)
                    }
                    _ => {
                        let frame =
                            DMat3::from_cols(DVec3::new(mean.z, 0.0, -mean.x), DVec3::Y, mean);
                        (frame, params[a * n + t - 1], false)
                    }
                };
                let shape = |p: [f64; 4]| if round { [p[0], p[0], 0.0, 0.0] } else { p };
                let best = shape(nelder_mead(start, |p| {
                    difference(&Ltc::of(frame, shape(p), magnitude), v, alpha, 3)
                }));
                params[a * n + t] = best;
                let inverse = Ltc::of(frame, best, magnitude).inverse;
                let inverse = inverse / inverse.y_axis.y;
                let stored = [
                    inverse.x_axis.x,
                    inverse.x_axis.z,
                    inverse.z_axis.x,
                    inverse.z_axis.z,
                    magnitude,
                    fresnel,
                ]
                .map(|value| value as f32);
                let rebuilt = DMat3::from_cols(
                    DVec3::new(f64::from(stored[0]), 0.0, f64::from(stored[1])),
                    DVec3::Y,
                    DVec3::new(f64::from(stored[2]), 0.0, f64::from(stored[3])),
                );
                let error = difference(&Ltc::new(rebuilt.inverse(), magnitude), v, alpha, 1);
                errors.push((error / magnitude, roughness, v.z));
                cells[a * n + t] = stored;
            }
        }
        let bytes: Vec<u8> = cells
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/ltc.bin");
        std::fs::write(path, bytes).unwrap();
        errors.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mean = errors.iter().map(|e| e.0).sum::<f64>() / errors.len() as f64;
        let median = errors[errors.len() / 2].0;
        let (worst, roughness, n_dot_v) = errors[errors.len() - 1];
        println!(
            "lobe error: mean {mean:.4}, median {median:.4}, worst {worst:.4} at roughness \
             {roughness:.3} and n·v {n_dot_v:.3}"
        );
        for limit in [0.05, 0.1, 0.2] {
            let over = errors.iter().filter(|e| e.0 > limit).count();
            println!("cells over {limit}: {over} of {}", errors.len());
        }
    }
}
