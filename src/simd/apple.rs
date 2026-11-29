use super::{PackedTile, store_tile_f32};
use crate::format::{GROUP_SIZE, Q4K128_BLOCK_BYTES, Q8K128_BLOCK_BYTES};
use std::arch::aarch64::*;
use std::ffi::c_int;

#[derive(Clone, Copy)]
pub(super) enum DotProduct {
    Sdot,
    Usdot,
}

impl DotProduct {
    pub(super) fn detect() -> Option<Self> {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return None;
        }
        Some(if std::arch::is_aarch64_feature_detected!("i8mm") {
            Self::Usdot
        } else {
            Self::Sdot
        })
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Sdot => "Apple Silicon NEON SDOT",
            Self::Usdot => "Apple Silicon NEON USDOT",
        }
    }

    // The features were checked at dispatch and the caller validated the tile.
    pub(super) unsafe fn run(self, tile: &PackedTile, q4: bool) {
        unsafe {
            match (self, q4) {
                (Self::Sdot, false) => dispatch::<false, false>(tile),
                (Self::Sdot, true) => dispatch::<true, false>(tile),
                (Self::Usdot, false) => dispatch::<false, true>(tile),
                (Self::Usdot, true) => dispatch::<true, true>(tile),
            }
        }
    }
}

#[inline]
unsafe fn dispatch<const Q4: bool, const I8MM: bool>(tile: &PackedTile) {
    unsafe {
        match tile.rows {
            6 => microkernel::<6, Q4, I8MM>(tile),
            5 => microkernel::<5, Q4, I8MM>(tile),
            4 => microkernel::<4, Q4, I8MM>(tile),
            3 => microkernel::<3, Q4, I8MM>(tile),
            2 => microkernel::<2, Q4, I8MM>(tile),
            1 => microkernel::<1, Q4, I8MM>(tile),
            _ => unreachable!(),
        }
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn microkernel<const ROWS: usize, const Q4: bool, const I8MM: bool>(tile: &PackedTile) {
    let (block_bytes, bias_offset) = if Q4 {
        (Q4K128_BLOCK_BYTES, 1024)
    } else {
        (Q8K128_BLOCK_BYTES, 2048)
    };
    let mut output = [[0.0; 16]; 6];

    // Keep two vectors of four output channels per row in registers.
    for half in 0..tile.n_valid.div_ceil(8) {
        let mut sums = [[vdupq_n_f32(0.0); 2]; ROWS];
        for group in 0..tile.k_groups {
            // SAFETY: dispatch validated each input row and packed block.
            unsafe {
                let block = tile.weights.add(group * block_bytes);
                let a = tile.a.add(group * GROUP_SIZE);
                let mut dots = [[vdupq_n_s32(0); 2]; ROWS];
                let mut weight_sums = [vdupq_n_s32(0); 2];
                let stride = if Q4 { 2 } else { 1 };
                for step in 0..32 / stride {
                    let weights = block.add(step * 64 + half * 32);
                    let a_step = a.add(step * stride * 4);
                    let w0 = vld1q_s8(weights.cast());
                    let w1 = vld1q_s8(weights.add(16).cast());
                    if Q4 {
                        let mask = vdupq_n_s8(15);
                        let zero = vdupq_n_s8(8);
                        let lo = [
                            vsubq_s8(vandq_s8(w0, mask), zero),
                            vsubq_s8(vandq_s8(w1, mask), zero),
                        ];
                        let hi = [
                            vsubq_s8(vandq_s8(vshrq_n_s8::<4>(w0), mask), zero),
                            vsubq_s8(vandq_s8(vshrq_n_s8::<4>(w1), mask), zero),
                        ];
                        accumulate::<ROWS, I8MM>(
                            &mut dots,
                            &mut weight_sums,
                            lo,
                            a_step,
                            tile.k_pad,
                        );
                        accumulate::<ROWS, I8MM>(
                            &mut dots,
                            &mut weight_sums,
                            hi,
                            a_step.add(4),
                            tile.k_pad,
                        );
                    } else {
                        accumulate::<ROWS, I8MM>(
                            &mut dots,
                            &mut weight_sums,
                            [w0, w1],
                            a_step,
                            tile.k_pad,
                        );
                    }
                }

                for col in 0..2 {
                    let offset = bias_offset + half * 32 + col * 16;
                    let bias = vld1q_s32(block.add(offset).cast());
                    // SDOT uses signed A = u8(A) - 128. Restore the exact U8
                    // product before subtracting the bias stored in the file.
                    // This also handles attention's zero-point-0 probabilities.
                    let correction = if I8MM {
                        vnegq_s32(bias)
                    } else {
                        vsubq_s32(vshlq_n_s32::<7>(weight_sums[col]), bias)
                    };
                    let ws = vld1q_f32(block.add(offset + 64).cast());
                    for row in 0..ROWS {
                        let sa = *tile.scales.add(row * tile.k_groups + group);
                        let dot = vcvtq_f32_s32(vaddq_s32(dots[row][col], correction));
                        let product = vmulq_f32(dot, vmulq_n_f32(ws, sa));
                        sums[row][col] = vaddq_f32(sums[row][col], product);
                    }
                }
            }
        }
        for row in 0..ROWS {
            unsafe {
                let dst = output[row].as_mut_ptr().add(half * 8);
                vst1q_f32(dst, sums[row][0]);
                vst1q_f32(dst.add(4), sums[row][1]);
            }
        }
    }
    unsafe {
        store_tile_f32(
            &output,
            ROWS,
            tile.out,
            tile.bias,
            tile.n_stride,
            tile.n_valid,
        );
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn accumulate<const ROWS: usize, const I8MM: bool>(
    dots: &mut [[int32x4_t; 2]; ROWS],
    weight_sums: &mut [int32x4_t; 2],
    weights: [int8x16_t; 2],
    a: *const u8,
    stride: usize,
) {
    if !I8MM {
        let ones = vdupq_n_s8(1);
        for col in 0..2 {
            weight_sums[col] = vdotq_s32(weight_sums[col], weights[col], ones);
        }
    }
    for (r, row) in dots.iter_mut().enumerate() {
        // Byte input can begin at any alignment. Duplicate its four bytes
        // so each output lane receives the same activation group.
        let bytes = unsafe { a.add(r * stride).cast::<u32>().read_unaligned() };
        if I8MM {
            let input = vdupq_n_u32(bytes);
            for col in 0..2 {
                // Stable Rust does not yet expose the I8MM intrinsic. The
                // runtime I8MM check guards this unsigned by signed dot.
                unsafe {
                    std::arch::asm!(
                        ".arch_extension i8mm",
                        "usdot {sum:v}.4s, {input:v}.16b, {weights:v}.16b",
                        sum = inout(vreg) row[col],
                        input = in(vreg) input,
                        weights = in(vreg) weights[col],
                        options(pure, nomem, nostack)
                    );
                }
            }
        } else {
            let input = vreinterpretq_s8_u32(vdupq_n_u32(bytes ^ 0x8080_8080));
            for col in 0..2 {
                row[col] = vdotq_s32(row[col], weights[col], input);
            }
        }
    }
}

// Accelerate's LP64 CBLAS ABI accepts 32-bit sizes on all Apple Silicon macOS releases.
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: c_int,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: f32,
        out: *mut f32,
        ldo: c_int,
    );
}

/// All dimensions must be positive and agree with the input and output slices.
pub(super) unsafe fn try_matmul_f32(
    a: &[f32],
    m: usize,
    k: usize,
    b: &[f32],
    n: usize,
    out: &mut [f32],
) -> bool {
    let (Ok(m), Ok(n), Ok(k)) = (c_int::try_from(m), c_int::try_from(n), c_int::try_from(k)) else {
        return false;
    };
    const ROW_MAJOR: c_int = 101;
    const NO_TRANSPOSE: c_int = 111;
    const TRANSPOSE: c_int = 112;
    // SAFETY: matmul_f32 checked all slice lengths and excluded zero sizes.
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            NO_TRANSPOSE,
            TRANSPOSE,
            m,
            n,
            k,
            1.0,
            a.as_ptr(),
            k,
            b.as_ptr(),
            k,
            0.0,
            out.as_mut_ptr(),
            n,
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use super::super::{PackedKernel, pack_attn_v_q8, pack_q4k128, pack_q8k128};
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn dot_kernels_match_scalar_for_padded_tiles_and_unsigned_attention() {
        let Some(backend) = DotProduct::detect() else {
            return;
        };
        let backends = match backend {
            DotProduct::Sdot => &[DotProduct::Sdot][..],
            DotProduct::Usdot => &[DotProduct::Sdot, DotProduct::Usdot][..],
        };
        let (channels, k, k_pad) = (13, 200, 256);
        let mut weights = vec![0.0; k * GROUP_SIZE];
        let mut rng = Rng::from_seed(42);
        rng.fill_randn(&mut weights);
        let cases = [
            (false, pack_q8k128(&weights[..channels * k], channels, k)),
            (true, pack_q4k128(&weights[..channels * k], channels, k)),
            (false, pack_attn_v_q8(&weights[..], &[])),
        ];
        let activations: Vec<u8> = (0..6 * k_pad).map(|i| (i * 73 + i / 7) as u8).collect();
        let scales = [0.02; 12];
        let bias = [0.15; 13];

        for (q4, weights) in &cases {
            // Deliberately misalign the packed byte slice.
            let mut packed = vec![0u8];
            packed.extend_from_slice(weights);
            let scalar = if *q4 {
                PackedKernel::Q4Scalar
            } else {
                PackedKernel::Q8Scalar
            };
            for rows in 1..=6 {
                let mut reference = [0.0; 6 * 13];
                let mut tile = PackedTile {
                    a: activations.as_ptr(),
                    scales: scales.as_ptr(),
                    weights: packed[1..].as_ptr(),
                    out: reference.as_mut_ptr(),
                    bias: Some(bias.as_ptr()),
                    rows,
                    k_pad,
                    k_groups: 2,
                    n_stride: channels,
                    n_valid: channels,
                };
                unsafe { tile.run(scalar, false) };
                for &backend in backends {
                    let mut result = [0.0; 6 * 13];
                    tile.out = result.as_mut_ptr();
                    unsafe { backend.run(&tile, *q4) };
                    for (&got, expected) in result.iter().zip(reference) {
                        assert!((got - expected).abs() <= 1e-5, "{got} vs {expected}");
                    }
                }
            }
        }
    }
}
