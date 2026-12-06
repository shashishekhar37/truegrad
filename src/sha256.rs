//! SHA-256 for checkpoint identity. The test vectors are the empty message
//! and `"abc"` from FIPS 180-4.

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const INITIAL: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

pub(crate) fn sha256(message: &[u8]) -> [u8; 32] {
    digest_with(message, compress)
}

/// Pads `message` and runs `compress` over every 64-byte block without
/// copying the message: only the last one or two blocks are built here.
fn digest_with(message: &[u8], compress: fn(&mut [u32; 8], &[u8])) -> [u8; 32] {
    let mut state = INITIAL;
    let whole = message.len() - message.len() % 64;
    compress(&mut state, &message[..whole]);
    let rest = &message[whole..];
    let mut tail = [0u8; 128];
    tail[..rest.len()].copy_from_slice(rest);
    tail[rest.len()] = 0x80;
    let tail_len = if rest.len() < 56 { 64 } else { 128 };
    let bit_len = (message.len() as u64).wrapping_mul(8);
    tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut state, &tail[..tail_len]);
    let mut out = [0u8; 32];
    for (index, word) in state.iter().enumerate() {
        out[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Compresses whole 64-byte blocks, with the CPU's SHA-256 instructions when
/// it has them.
fn compress(state: &mut [u32; 8], blocks: &[u8]) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            // SAFETY: the `sha2` feature was detected on this CPU just above.
            unsafe { arm::compress(state, blocks) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86::available() {
            // SAFETY: `available` detected SHA, SSSE3, and SSE4.1 just above.
            unsafe { x86::compress(state, blocks) };
            return;
        }
    }
    compress_portable(state, blocks);
}

/// Whether [`sha256`] runs on SHA-256 instructions on this CPU.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn hardware_accelerated() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("sha2")
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::available()
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        false
    }
}

fn compress_portable(state: &mut [u32; 8], blocks: &[u8]) {
    debug_assert_eq!(blocks.len() % 64, 0);
    for chunk in blocks.chunks_exact(64) {
        let mut words = [0u32; 64];
        for (index, block) in chunk.chunks_exact(4).enumerate() {
            words[index] = u32::from_be_bytes(block.try_into().expect("4 bytes"));
        }
        for index in 16..64 {
            let s0 = words[index - 15].rotate_right(7)
                ^ words[index - 15].rotate_right(18)
                ^ (words[index - 15] >> 3);
            let s1 = words[index - 2].rotate_right(17)
                ^ words[index - 2].rotate_right(19)
                ^ (words[index - 2] >> 10);
            words[index] = words[index - 16]
                .wrapping_add(s0)
                .wrapping_add(words[index - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for index in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choose = (e & f) ^ (!e & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(choose)
                .wrapping_add(K[index])
                .wrapping_add(words[index]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(value);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::K;
    use std::arch::aarch64::*;

    /// SHA-256 with the Armv8 cryptography extension.
    ///
    /// # Safety
    ///
    /// The CPU must support the `sha2` feature.
    #[target_feature(enable = "sha2")]
    pub(super) unsafe fn compress(state: &mut [u32; 8], blocks: &[u8]) {
        debug_assert_eq!(blocks.len() % 64, 0);
        let mut abcd = vld1q_u32(state.as_ptr());
        let mut efgh = vld1q_u32(state.as_ptr().add(4));
        for block in blocks.chunks_exact(64) {
            let saved_abcd = abcd;
            let saved_efgh = efgh;
            let ptr = block.as_ptr();
            let mut msg = [
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(16)))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(32)))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(48)))),
            ];
            for group in 0..16 {
                let words = msg[group % 4];
                let tmp = vaddq_u32(words, vld1q_u32(K.as_ptr().add(group * 4)));
                let previous = abcd;
                abcd = vsha256hq_u32(previous, efgh, tmp);
                efgh = vsha256h2q_u32(efgh, previous, tmp);
                if group < 12 {
                    msg[group % 4] = vsha256su1q_u32(
                        vsha256su0q_u32(words, msg[(group + 1) % 4]),
                        msg[(group + 2) % 4],
                        msg[(group + 3) % 4],
                    );
                }
            }
            abcd = vaddq_u32(abcd, saved_abcd);
            efgh = vaddq_u32(efgh, saved_efgh);
        }
        vst1q_u32(state.as_mut_ptr(), abcd);
        vst1q_u32(state.as_mut_ptr().add(4), efgh);
    }
}

pub(crate) fn hex(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::K;
    use std::arch::x86_64::*;

    pub(super) fn available() -> bool {
        is_x86_feature_detected!("sha")
            && is_x86_feature_detected!("ssse3")
            && is_x86_feature_detected!("sse4.1")
    }

    /// SHA-256 with the x86 SHA extensions.
    ///
    /// # Safety
    ///
    /// The CPU must support SHA, SSSE3, and SSE4.1; see [`available`].
    #[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
    pub(super) unsafe fn compress(state: &mut [u32; 8], blocks: &[u8]) {
        debug_assert_eq!(blocks.len() % 64, 0);
        // Big-endian words within each 16-byte lane.
        let swap = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b, 0x0405_0607_0001_0203);
        // The instructions keep the state as (A, B, E, F) and (C, D, G, H).
        let dcba = _mm_loadu_si128(state.as_ptr().cast());
        let hgfe = _mm_loadu_si128(state.as_ptr().add(4).cast());
        let cdab = _mm_shuffle_epi32(dcba, 0xB1);
        let efgh = _mm_shuffle_epi32(hgfe, 0x1B);
        let mut abef = _mm_alignr_epi8(cdab, efgh, 8);
        let mut cdgh = _mm_blend_epi16(efgh, cdab, 0xF0);
        for block in blocks.chunks_exact(64) {
            let saved_abef = abef;
            let saved_cdgh = cdgh;
            let ptr = block.as_ptr().cast::<__m128i>();
            let mut msg = [
                _mm_shuffle_epi8(_mm_loadu_si128(ptr), swap),
                _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(1)), swap),
                _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(2)), swap),
                _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(3)), swap),
            ];
            for group in 0..16 {
                if group >= 4 {
                    // W[t..t+4] from W[t-16..t]: msg holds the last four groups.
                    let oldest = msg[group % 4];
                    let next = msg[(group + 1) % 4];
                    let third = msg[(group + 2) % 4];
                    let newest = msg[(group + 3) % 4];
                    let partial = _mm_add_epi32(
                        _mm_sha256msg1_epu32(oldest, next),
                        _mm_alignr_epi8(newest, third, 4),
                    );
                    msg[group % 4] = _mm_sha256msg2_epu32(partial, newest);
                }
                // Four rounds: two per instruction, with W + K for each pair.
                let round_keys = _mm_loadu_si128(K.as_ptr().add(group * 4).cast());
                let words = _mm_add_epi32(msg[group % 4], round_keys);
                cdgh = _mm_sha256rnds2_epu32(cdgh, abef, words);
                abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(words, 0x0E));
            }
            abef = _mm_add_epi32(abef, saved_abef);
            cdgh = _mm_add_epi32(cdgh, saved_cdgh);
        }
        let feba = _mm_shuffle_epi32(abef, 0x1B);
        let dchg = _mm_shuffle_epi32(cdgh, 0xB1);
        let dcba = _mm_blend_epi16(feba, dchg, 0xF0);
        let hgef = _mm_alignr_epi8(dchg, feba, 8);
        _mm_storeu_si128(state.as_mut_ptr().cast(), dcba);
        _mm_storeu_si128(state.as_mut_ptr().add(4).cast(), hgef);
    }
}

#[cfg(test)]
mod tests {
    use super::{compress_portable, digest_with, hardware_accelerated, hex, sha256};

    #[test]
    fn fips_vectors() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn long_message_vector() {
        // FIPS 180-4, two-block message.
        assert_eq!(
            hex(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            hex(&sha256(&vec![b'a'; 1_000_000])),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn every_padding_length_matches_the_portable_path() {
        let data: Vec<u8> = (0..300u32).map(|value| (value * 31 % 251) as u8).collect();
        for len in 0..data.len() {
            let fast = sha256(&data[..len]);
            let portable = digest_with(&data[..len], compress_portable);
            assert_eq!(fast, portable, "length {len}");
        }
    }

    /// CI sets `TRUEGRAD_REQUIRE_SHA_HW=1` on machines that have SHA-256
    /// instructions, so a green run proves the hardware path, not only the
    /// portable fallback, matched the vectors above.
    #[test]
    fn hardware_path_runs_where_ci_requires_it() {
        if std::env::var_os("TRUEGRAD_REQUIRE_SHA_HW").is_some() {
            assert!(
                hardware_accelerated(),
                "this CPU did not take the SHA-256 hardware path"
            );
        }
    }
}
