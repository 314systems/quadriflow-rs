//! Small linear-algebra types and the field math helpers of QuadriFlow
//! (`field-math.hpp`).

use std::ops::{
    Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign,
};

/// `2.93873587705571876e-39f` of the original (smallest normal f32).
pub const RCPOVERFLOW: f64 = 2.938_735_877_055_719e-39;
pub const PI: f64 = std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Vector3
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Vector3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vector3 {
    pub const ZERO: Vector3 = Vector3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const UNIT_X: Vector3 = Vector3 {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    pub fn squared_norm(self) -> f64 {
        self.dot(self)
    }
    #[inline]
    pub fn norm(self) -> f64 {
        self.squared_norm().sqrt()
    }
    /// Same semantics as Eigen's `normalized()`: a zero vector stays zero.
    #[inline]
    pub fn normalized(self) -> Self {
        let n = self.squared_norm();
        if n > 0.0 { self / n.sqrt() } else { self }
    }
    #[inline]
    pub fn normalize(&mut self) {
        *self = self.normalized();
    }
    #[inline]
    pub fn is_zero(self) -> bool {
        self.x == 0.0 && self.y == 0.0 && self.z == 0.0
    }
    #[inline]
    pub fn get(self, i: usize) -> f64 {
        match i {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }
    #[inline]
    pub fn set(&mut self, i: usize, v: f64) {
        match i {
            0 => self.x = v,
            1 => self.y = v,
            _ => self.z = v,
        }
    }
}

impl Add for Vector3 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for Vector3 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Neg for Vector3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}
impl Mul<f64> for Vector3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}
impl Mul<Vector3> for f64 {
    type Output = Vector3;
    #[inline]
    fn mul(self, v: Vector3) -> Vector3 {
        v * self
    }
}
impl Div<f64> for Vector3 {
    type Output = Self;
    #[inline]
    fn div(self, s: f64) -> Self {
        Self::new(self.x / s, self.y / s, self.z / s)
    }
}
impl AddAssign for Vector3 {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}
impl SubAssign for Vector3 {
    #[inline]
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o;
    }
}
impl MulAssign<f64> for Vector3 {
    #[inline]
    fn mul_assign(&mut self, s: f64) {
        *self = *self * s;
    }
}
impl DivAssign<f64> for Vector3 {
    #[inline]
    fn div_assign(&mut self, s: f64) {
        *self = *self / s;
    }
}

// ---------------------------------------------------------------------------
// Vector2 (f64)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Vector2 {
    pub x: f64,
    pub y: f64,
}

impl Vector2 {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

// ---------------------------------------------------------------------------
// Vector2i
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Vector2i(pub [i32; 2]);

impl Vector2i {
    pub const ZERO: Vector2i = Vector2i([0, 0]);
    #[inline]
    pub const fn new(x: i32, y: i32) -> Self {
        Self([x, y])
    }
    #[inline]
    pub fn x(self) -> i32 {
        self.0[0]
    }
    #[inline]
    pub fn y(self) -> i32 {
        self.0[1]
    }
    #[inline]
    pub fn is_zero(self) -> bool {
        self.0[0] == 0 && self.0[1] == 0
    }
    /// `array().abs().sum()`
    #[inline]
    pub fn abs_sum(self) -> i32 {
        self.0[0].abs() + self.0[1].abs()
    }
    #[inline]
    pub fn abs(self) -> Self {
        Self::new(self.0[0].abs(), self.0[1].abs())
    }
    #[inline]
    pub fn signum(self) -> Self {
        Self::new(self.0[0].signum(), self.0[1].signum())
    }
}

impl Index<usize> for Vector2i {
    type Output = i32;
    #[inline]
    fn index(&self, i: usize) -> &i32 {
        &self.0[i]
    }
}
impl IndexMut<usize> for Vector2i {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut i32 {
        &mut self.0[i]
    }
}
impl Add for Vector2i {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.0[0] + o.0[0], self.0[1] + o.0[1])
    }
}
impl Sub for Vector2i {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.0[0] - o.0[0], self.0[1] - o.0[1])
    }
}
impl Neg for Vector2i {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.0[0], -self.0[1])
    }
}
impl Div<i32> for Vector2i {
    type Output = Self;
    /// Truncating division, like Eigen's integer division.
    #[inline]
    fn div(self, s: i32) -> Self {
        Self::new(self.0[0] / s, self.0[1] / s)
    }
}
impl AddAssign for Vector2i {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}
impl SubAssign for Vector2i {
    #[inline]
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o;
    }
}

pub type Vector3i = [i32; 3];
pub type Vector4i = [i32; 4];

/// Undirected edge with sorted endpoints (`DEdge`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DEdge {
    pub x: i32,
    pub y: i32,
}

impl DEdge {
    #[inline]
    pub fn new(a: i32, b: i32) -> Self {
        if a > b {
            Self { x: b, y: a }
        } else {
            Self { x: a, y: b }
        }
    }
}

// ---------------------------------------------------------------------------
// 3x3 matrices (only what is needed)
// ---------------------------------------------------------------------------

/// Column-major 3x3 matrix.
#[derive(Copy, Clone, Debug, Default)]
pub struct Matrix3 {
    pub cols: [Vector3; 3],
}

impl Matrix3 {
    pub fn from_cols(c0: Vector3, c1: Vector3, c2: Vector3) -> Self {
        Self { cols: [c0, c1, c2] }
    }
    #[inline]
    pub fn at(&self, r: usize, c: usize) -> f64 {
        self.cols[c].get(r)
    }
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f64) {
        self.cols[c].set(r, v);
    }
    pub fn mul_vec(&self, v: Vector3) -> Vector3 {
        self.cols[0] * v.x + self.cols[1] * v.y + self.cols[2] * v.z
    }
    pub fn inverse(&self) -> Matrix3 {
        let a = |r, c| self.at(r, c);
        let c00 = a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1);
        let c01 = a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2);
        let c02 = a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0);
        let det = a(0, 0) * c00 + a(0, 1) * c01 + a(0, 2) * c02;
        let inv_det = 1.0 / det;
        let mut m = Matrix3::default();
        m.set(0, 0, c00 * inv_det);
        m.set(1, 0, c01 * inv_det);
        m.set(2, 0, c02 * inv_det);
        m.set(0, 1, (a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2)) * inv_det);
        m.set(1, 1, (a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0)) * inv_det);
        m.set(2, 1, (a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1)) * inv_det);
        m.set(0, 2, (a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1)) * inv_det);
        m.set(1, 2, (a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2)) * inv_det);
        m.set(2, 2, (a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0)) * inv_det);
        m
    }

    /// Same as Eigen's `AngleAxisd(angle, axis).toRotationMatrix()`, which does
    /// not normalize `axis` itself.
    pub fn angle_axis(angle: f64, axis: Vector3) -> Matrix3 {
        let sin_axis = axis * angle.sin();
        let c = angle.cos();
        let cos1_axis = axis * (1.0 - c);
        let mut m = Matrix3::default();
        let tmp = cos1_axis.x * axis.y;
        m.set(0, 1, tmp - sin_axis.z);
        m.set(1, 0, tmp + sin_axis.z);
        let tmp = cos1_axis.x * axis.z;
        m.set(0, 2, tmp + sin_axis.y);
        m.set(2, 0, tmp - sin_axis.y);
        let tmp = cos1_axis.y * axis.z;
        m.set(1, 2, tmp - sin_axis.x);
        m.set(2, 1, tmp + sin_axis.x);
        m.set(0, 0, cos1_axis.x * axis.x + c);
        m.set(1, 1, cos1_axis.y * axis.y + c);
        m.set(2, 2, cos1_axis.z * axis.z + c);
        m
    }
}

/// 2x3 matrix stored as two rows (used for `triangle_space`).
#[derive(Copy, Clone, Debug, Default)]
pub struct Matrix23 {
    pub rows: [Vector3; 2],
}

impl Matrix23 {
    #[inline]
    pub fn mul_vec(&self, v: Vector3) -> Vector2 {
        Vector2::new(self.rows[0].dot(v), self.rows[1].dot(v))
    }
}

// ---------------------------------------------------------------------------
// Field math
// ---------------------------------------------------------------------------

#[inline]
pub fn fast_acos(x: f64) -> f64 {
    let negate = if x < 0.0 { 1.0 } else { 0.0 };
    let x = x.abs();
    let mut ret = -0.018_729_3_f32 as f64;
    ret *= x;
    ret += 0.074_261_0_f32 as f64;
    ret *= x;
    ret -= 0.212_114_4_f32 as f64;
    ret *= x;
    ret += 1.570_728_8_f32 as f64;
    ret *= (1.0 - x).sqrt();
    ret -= 2.0 * negate * ret;
    negate * PI + ret
}

#[inline]
pub fn signum(value: f64) -> f64 {
    1.0_f64.copysign(value)
}

/// Always-positive modulo function (assumes b > 0)
#[inline]
pub fn modulo(a: i32, b: i32) -> i32 {
    let r = a % b;
    if r < 0 { r + b } else { r }
}

#[inline]
pub fn rotate90_by(q: Vector3, n: Vector3, amount: i32) -> Vector3 {
    (if amount & 1 != 0 { n.cross(q) } else { q }) * if amount < 2 { 1.0 } else { -1.0 }
}

#[inline]
pub fn rshift90(shift: Vector2i, amount: i32) -> Vector2i {
    let mut shift = shift;
    if amount & 1 != 0 {
        shift = Vector2i::new(-shift.y(), shift.x());
    }
    if amount >= 2 {
        shift = -shift;
    }
    shift
}

#[inline]
pub fn compat_orientation_extrinsic_index_4(
    q0: Vector3,
    n0: Vector3,
    q1: Vector3,
    n1: Vector3,
) -> (i32, i32) {
    let a = [q0, n0.cross(q0)];
    let b = [q1, n1.cross(q1)];
    let mut best_score = f64::NEG_INFINITY;
    let mut best_a = 0;
    let mut best_b = 0;
    for i in 0..2 {
        for j in 0..2 {
            let score = a[i].dot(b[j]).abs();
            if score > best_score {
                best_a = i;
                best_b = j;
                best_score = score;
            }
        }
    }
    let mut bb = best_b as i32;
    if a[best_a].dot(b[best_b]) < 0.0 {
        bb += 2;
    }
    (best_a as i32, bb)
}

#[inline]
pub fn compat_orientation_extrinsic_4(
    q0: Vector3,
    n0: Vector3,
    q1: Vector3,
    n1: Vector3,
) -> (Vector3, Vector3) {
    let a = [q0, n0.cross(q0)];
    let b = [q1, n1.cross(q1)];
    let mut best_score = f64::NEG_INFINITY;
    let mut best_a = 0;
    let mut best_b = 0;
    for i in 0..2 {
        for j in 0..2 {
            let score = a[i].dot(b[j]).abs();
            if score > best_score + 1e-6 {
                best_a = i;
                best_b = j;
                best_score = score;
            }
        }
    }
    let dp = a[best_a].dot(b[best_b]);
    (a[best_a], b[best_b] * signum(dp))
}

#[inline]
pub fn middle_point(p0: Vector3, n0: Vector3, p1: Vector3, n1: Vector3) -> Vector3 {
    let n0p0 = n0.dot(p0);
    let n0p1 = n0.dot(p1);
    let n1p0 = n1.dot(p0);
    let n1p1 = n1.dot(p1);
    let n0n1 = n0.dot(n1);
    let denom = 1.0 / (1.0 - n0n1 * n0n1 + 1e-4_f32 as f64);
    let lambda_0 = 2.0 * (n0p1 - n0p0 - n0n1 * (n1p0 - n1p1)) * denom;
    let lambda_1 = 2.0 * (n1p0 - n1p1 - n0n1 * (n0p1 - n0p0)) * denom;
    (p0 + p1) * 0.5 - (n0 * lambda_0 + n1 * lambda_1) * 0.25
}

/// Lattice spacing along the `q` and `t = n × q` axes, with the reciprocals the
/// position functions multiply by.
#[derive(Copy, Clone, Debug)]
pub struct Scale {
    pub x: f64,
    pub y: f64,
    pub inv_x: f64,
    pub inv_y: f64,
}

impl Scale {
    #[inline]
    pub fn new(x: f64, y: f64) -> Self {
        Self {
            x,
            y,
            inv_x: 1.0 / x,
            inv_y: 1.0 / y,
        }
    }

    #[inline]
    pub fn uniform(s: f64) -> Self {
        Self::new(s, s)
    }
}

#[inline]
pub fn position_floor_4(o: Vector3, q: Vector3, n: Vector3, p: Vector3, scale: Scale) -> Vector3 {
    let t = n.cross(q);
    let d = p - o;
    o + q * ((q.dot(d) * scale.inv_x).floor() * scale.x)
        + t * ((t.dot(d) * scale.inv_y).floor() * scale.y)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn compat_position_extrinsic_4(
    p0: Vector3,
    n0: Vector3,
    q0: Vector3,
    o0: Vector3,
    p1: Vector3,
    n1: Vector3,
    q1: Vector3,
    o1: Vector3,
    scale0: Scale,
    scale1: Scale,
) -> (Vector3, Vector3) {
    let t0 = n0.cross(q0);
    let t1 = n1.cross(q1);
    let middle = middle_point(p0, n0, p1, n1);
    let o0p = position_floor_4(o0, q0, n0, middle, scale0);
    let o1p = position_floor_4(o1, q1, n1, middle, scale1);

    let mut best_cost = f64::INFINITY;
    let mut best_i = -1i32;
    let mut best_j = -1i32;
    for i in 0..4 {
        let o0t =
            o0p + (q0 * ((i & 1) as f64 * scale0.x) + t0 * (((i & 2) >> 1) as f64 * scale0.y));
        for j in 0..4 {
            let o1t =
                o1p + (q1 * ((j & 1) as f64 * scale1.x) + t1 * (((j & 2) >> 1) as f64 * scale1.y));
            let cost = (o0t - o1t).squared_norm();
            if cost < best_cost {
                best_i = i;
                best_j = j;
                best_cost = cost;
            }
        }
    }
    // With NaN inputs no candidate is selected; mimic the C++ behaviour of
    // using index -1 (all bits set).
    (
        o0p + (q0 * ((best_i & 1) as f64 * scale0.x)
            + t0 * (((best_i & 2) >> 1) as f64 * scale0.y)),
        o1p + (q1 * ((best_j & 1) as f64 * scale1.x)
            + t1 * (((best_j & 2) >> 1) as f64 * scale1.y)),
    )
}

#[inline]
pub fn position_round_4(o: Vector3, q: Vector3, n: Vector3, p: Vector3, scale: Scale) -> Vector3 {
    let t = n.cross(q);
    let d = p - o;
    o + q * ((q.dot(d) * scale.inv_x).round() * scale.x)
        + t * ((t.dot(d) * scale.inv_y).round() * scale.y)
}

#[inline]
pub fn position_floor_index_4(
    o: Vector3,
    q: Vector3,
    n: Vector3,
    p: Vector3,
    scale: Scale,
) -> Vector2i {
    let t = n.cross(q);
    let d = p - o;
    Vector2i::new(
        (q.dot(d) * scale.inv_x).floor() as i32,
        (t.dot(d) * scale.inv_y).floor() as i32,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn compat_position_extrinsic_index_4(
    p0: Vector3,
    n0: Vector3,
    q0: Vector3,
    o0: Vector3,
    p1: Vector3,
    n1: Vector3,
    q1: Vector3,
    o1: Vector3,
    scale0: Scale,
    scale1: Scale,
) -> (Vector2i, Vector2i, f64) {
    let t0 = n0.cross(q0);
    let t1 = n1.cross(q1);
    let middle = middle_point(p0, n0, p1, n1);
    let o0p = position_floor_index_4(o0, q0, n0, middle, scale0);
    let o1p = position_floor_index_4(o1, q1, n1, middle, scale1);

    let mut best_cost = f64::INFINITY;
    let mut best_i = -1i32;
    let mut best_j = -1i32;
    for i in 0..4 {
        let o0t = o0
            + (q0 * (((i & 1) + o0p[0]) as f64 * scale0.x)
                + t0 * ((((i & 2) >> 1) + o0p[1]) as f64 * scale0.y));
        for j in 0..4 {
            let o1t = o1
                + (q1 * (((j & 1) + o1p[0]) as f64 * scale1.x)
                    + t1 * ((((j & 2) >> 1) + o1p[1]) as f64 * scale1.y));
            let cost = (o0t - o1t).squared_norm();
            if cost < best_cost {
                best_i = i;
                best_j = j;
                best_cost = cost;
            }
        }
    }
    (
        Vector2i::new((best_i & 1) + o0p[0], ((best_i & 2) >> 1) + o0p[1]),
        Vector2i::new((best_j & 1) + o1p[0], ((best_j & 2) >> 1) + o1p[1]),
        best_cost,
    )
}

pub fn coordinate_system(a: Vector3) -> (Vector3, Vector3) {
    let c = if a.x.abs() > a.y.abs() {
        let inv_len = 1.0 / (a.x * a.x + a.z * a.z).sqrt();
        Vector3::new(a.z * inv_len, 0.0, -a.x * inv_len)
    } else {
        let inv_len = 1.0 / (a.y * a.y + a.z * a.z).sqrt();
        Vector3::new(0.0, a.z * inv_len, -a.y * inv_len)
    };
    let b = c.cross(a);
    (b, c)
}

pub fn rotate_vector_into_plane(
    q: Vector3,
    source_normal: Vector3,
    target_normal: Vector3,
) -> Vector3 {
    let cos_theta = source_normal.dot(target_normal);
    let mut q = q;
    if cos_theta < 0.9999_f32 as f64 {
        if cos_theta < -0.9999_f32 as f64 {
            return -q;
        }
        let axis = source_normal.cross(target_normal);
        q = q * cos_theta
            + axis.cross(q)
            + axis * (axis.dot(q) * (1.0 - cos_theta) / axis.dot(axis));
    }
    q
}

// ---------------------------------------------------------------------------
// Directed-edge helpers
// ---------------------------------------------------------------------------

#[inline]
pub fn dedge_prev_3(e: i32) -> i32 {
    if e % 3 == 0 { e + 2 } else { e - 1 }
}

#[inline]
pub fn dedge_next_3(e: i32) -> i32 {
    if e % 3 == 2 { e - 2 } else { e + 1 }
}

#[inline]
pub fn dedge_prev(e: i32, deg: i32) -> i32 {
    if e % deg == 0 { e + (deg - 1) } else { e - 1 }
}

// ---------------------------------------------------------------------------
// Random numbers (PCG32, as bundled with the original implementation)
//
// Ported from `pcg32.h` (Wenzel Jakob, 2015), a tiny version of the PCG random
// number generator developed by Melissa O'Neill (https://www.pcg-random.org),
// licensed under the Apache License, Version 2.0. See NOTICE.
// ---------------------------------------------------------------------------

const PCG32_DEFAULT_STATE: u64 = 0x853c_49e6_748f_ea9b;
const PCG32_DEFAULT_STREAM: u64 = 0xda3e_39cb_94b9_5bdb;
const PCG32_MULT: u64 = 0x5851_f42d_4c95_7f2d;

#[derive(Clone, Debug)]
pub struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Default for Pcg32 {
    fn default() -> Self {
        Self {
            state: PCG32_DEFAULT_STATE,
            inc: PCG32_DEFAULT_STREAM,
        }
    }
}

impl Pcg32 {
    pub fn new(initstate: u64, initseq: u64) -> Self {
        let mut r = Self {
            state: 0,
            inc: (initseq << 1) | 1,
        };
        r.next_u32();
        r.state = r.state.wrapping_add(initstate);
        r.next_u32();
        r
    }

    pub fn next_u32(&mut self) -> u32 {
        let oldstate = self.state;
        self.state = oldstate.wrapping_mul(PCG32_MULT).wrapping_add(self.inc);
        let xorshifted = (((oldstate >> 18) ^ oldstate) >> 27) as u32;
        let rot = (oldstate >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    pub fn next_bounded(&mut self, bound: u32) -> u32 {
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u32();
            if r >= threshold {
                return r % bound;
            }
        }
    }

    /// Uniform double in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        let bits = ((self.next_u32() as u64) << 20) | 0x3ff0_0000_0000_0000;
        f64::from_bits(bits) - 1.0
    }

    /// Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.next_bounded((i + 1) as u32) as usize;
            v.swap(i, j);
        }
    }
}
