//! Pure-Rust, zero-dependency FLAC metadata reader, decoder, and encoder (M2).
//!
//! Interoperable with `libFLAC` and original `sox` in both directions.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use crate::error::{CoreError, Result};
use crate::format::{
    AudioFormat, AudioMetadata, Encoding, FileFormat, FileFormatOptions, MAX_BUFFER_SAMPLES,
};
use crate::pipeline::{f64_to_signed_pcm, signed_pcm_to_f64, AudioBuffer};

const MAX_FLAC_FILE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_META_BLOCKS: usize = 256;
const DEFAULT_BLOCK_SIZE: usize = 1024;

// ---- Table-driven CRC-8 (poly 0x07) & CRC-16 (poly 0x8005) ----

const fn build_crc8_table() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u8;
        let mut b = 0;
        while b < 8 {
            if (crc & 0x80) != 0 {
                crc = (crc << 1) ^ 0x07;
            } else {
                crc <<= 1;
            }
            b += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const fn build_crc16_table() -> [u16; 256] {
    let mut table = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u16) << 8;
        let mut b = 0;
        while b < 8 {
            if (crc & 0x8000) != 0 {
                crc = (crc << 1) ^ 0x8005;
            } else {
                crc <<= 1;
            }
            b += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC8_TABLE: [u8; 256] = build_crc8_table();
const CRC16_TABLE: [u16; 256] = build_crc16_table();

fn crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &b in data {
        crc = CRC8_TABLE[usize::from(crc ^ b)];
    }
    crc
}

fn crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &b in data {
        crc = (crc << 8) ^ CRC16_TABLE[usize::from(((crc >> 8) as u8) ^ b)];
    }
    crc
}

// ---- Minimal pure-Rust MD5 (RFC 1321) for FLAC STREAMINFO ----

fn md5_digest(data: &[u8]) -> [u8; 16] {
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];

    let mut a0: u32 = 0x67452301;
    let mut b0: u32 = 0xefcdab89;
    let mut c0: u32 = 0x98badcfe;
    let mut d0: u32 = 0x10325476;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = if i < 16 {
                ((b & c) | ((!b) & d), i)
            } else if i < 32 {
                ((d & b) | ((!d) & c), (5 * i + 1) % 16)
            } else if i < 48 {
                (b ^ c ^ d, (3 * i + 5) % 16)
            } else {
                (c ^ (b | (!d)), (7 * i) % 16)
            };
            let temp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(S[i]));
            a = temp;
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }

    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&b0.to_le_bytes());
    out[8..12].copy_from_slice(&c0.to_le_bytes());
    out[12..16].copy_from_slice(&d0.to_le_bytes());
    out
}

// ---- BitReader (MSB-first, 64-bit bit reservoir) ----

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    /// Left-aligned bit reservoir: top `bits` bits are valid, lower bits are 0.
    buf: u64,
    /// Number of valid bits currently in `buf` (`0..=64`).
    bits: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.bits == 0 && self.byte_pos + 8 <= self.data.len() {
            let p = self.byte_pos;
            self.buf = u64::from_be_bytes([
                self.data[p],
                self.data[p + 1],
                self.data[p + 2],
                self.data[p + 3],
                self.data[p + 4],
                self.data[p + 5],
                self.data[p + 6],
                self.data[p + 7],
            ]);
            self.byte_pos = p + 8;
            self.bits = 64;
            return;
        }
        if self.bits <= 32 && self.byte_pos + 4 <= self.data.len() {
            let p = self.byte_pos;
            let word = u32::from_be_bytes([
                self.data[p],
                self.data[p + 1],
                self.data[p + 2],
                self.data[p + 3],
            ]);
            self.buf |= u64::from(word) << (32 - self.bits);
            self.byte_pos = p + 4;
            self.bits += 32;
            return;
        }
        while self.bits <= 56 && self.byte_pos < self.data.len() {
            self.buf |= u64::from(self.data[self.byte_pos]) << (56 - self.bits);
            self.byte_pos += 1;
            self.bits += 8;
        }
    }

    #[inline(always)]
    fn read_bit(&mut self) -> Result<u8> {
        if self.bits == 0 {
            self.refill();
            if self.bits == 0 {
                return Err(CoreError::InvalidInput(
                    "unexpected EOF in FLAC bitstream".to_string(),
                ));
            }
        }
        let bit = (self.buf >> 63) as u8;
        self.buf <<= 1;
        self.bits -= 1;
        Ok(bit)
    }

    #[inline(always)]
    fn read_u64(&mut self, bits: u8) -> Result<u64> {
        if bits == 0 {
            return Ok(0);
        }
        if bits > 64 {
            return Err(CoreError::InvalidInput(
                "bit read exceeds 64 bits".to_string(),
            ));
        }
        let n = u32::from(bits);
        if n <= 56 {
            if self.bits < n {
                self.refill();
                if self.bits < n {
                    self.refill();
                    if self.bits < n {
                        return Err(CoreError::InvalidInput(
                            "unexpected EOF in FLAC bitstream".to_string(),
                        ));
                    }
                }
            }
            let val = self.buf >> (64 - n);
            self.buf <<= n;
            self.bits -= n;
            Ok(val)
        } else {
            let hi = self.read_u64(32)?;
            let lo_bits = bits - 32;
            let lo = self.read_u64(lo_bits)?;
            Ok((hi << lo_bits) | lo)
        }
    }

    #[inline(always)]
    fn read_i64(&mut self, bits: u8) -> Result<i64> {
        if bits == 0 {
            return Ok(0);
        }
        let raw = self.read_u64(bits)?;
        let shift = 64 - u32::from(bits);
        Ok(((raw << shift) as i64) >> shift)
    }

    #[inline(always)]
    fn read_unary(&mut self) -> Result<u64> {
        let mut count = 0u64;
        loop {
            if self.bits == 0 {
                self.refill();
                if self.bits == 0 {
                    return Err(CoreError::InvalidInput(
                        "unexpected EOF in FLAC bitstream".to_string(),
                    ));
                }
            }
            let lz = self.buf.leading_zeros();
            if lz < self.bits {
                let consume = lz + 1;
                self.buf = if consume == 64 {
                    0
                } else {
                    self.buf << consume
                };
                self.bits -= consume;
                return Ok(count + u64::from(lz));
            }
            count += u64::from(self.bits);
            self.buf = 0;
            self.bits = 0;
            if count > 1_000_000 {
                return Err(CoreError::InvalidInput(
                    "FLAC unary code too long".to_string(),
                ));
            }
        }
    }

    /// Fused unary + `k`-bit Rice remainder + branchless zigzag decode (1 refill per sample).
    #[inline(always)]
    fn read_rice_signed(&mut self, k: u8) -> Result<i64> {
        let k_u32 = u32::from(k);
        if self.bits < 32 {
            self.refill();
        }
        let lz = self.buf.leading_zeros();
        let need = lz.saturating_add(1).saturating_add(k_u32);
        if lz < self.bits && need <= self.bits {
            let q = u64::from(lz);
            let shift1 = lz + 1;
            self.buf = if shift1 == 64 { 0 } else { self.buf << shift1 };
            self.bits -= shift1;
            let r = if k_u32 == 0 {
                0
            } else {
                let v = self.buf >> (64 - k_u32);
                self.buf <<= k_u32;
                self.bits -= k_u32;
                v
            };
            let folded = (q << k_u32) | r;
            return Ok(((folded >> 1) as i64) ^ -((folded & 1) as i64));
        }
        let q = self.read_unary()?;
        let r = if k == 0 { 0 } else { self.read_u64(k)? };
        let folded = (q << k) | r;
        Ok(((folded >> 1) as i64) ^ -((folded & 1) as i64))
    }

    /// Number of bytes fully consumed from `self.data` (valid after `align_to_byte`).
    #[inline]
    fn consumed_bytes(&self) -> usize {
        self.byte_pos.saturating_sub((self.bits / 8) as usize)
    }

    #[inline]
    fn align_to_byte(&mut self) {
        let rem = self.bits & 7;
        if rem != 0 {
            self.buf <<= rem;
            self.bits -= rem;
        }
    }

    #[inline(always)]
    fn read_byte(&mut self) -> Result<u8> {
        Ok(self.read_u64(8)? as u8)
    }

    fn read_utf8_u64(&mut self) -> Result<u64> {
        let first = self.read_byte()?;
        if (first & 0x80) == 0 {
            return Ok(u64::from(first));
        }
        let (mut val, extra) = if (first & 0xE0) == 0xC0 {
            (u64::from(first & 0x1F), 1)
        } else if (first & 0xF0) == 0xE0 {
            (u64::from(first & 0x0F), 2)
        } else if (first & 0xF8) == 0xF0 {
            (u64::from(first & 0x07), 3)
        } else if (first & 0xFC) == 0xF8 {
            (u64::from(first & 0x03), 4)
        } else if (first & 0xFE) == 0xFC {
            (u64::from(first & 0x01), 5)
        } else if first == 0xFE {
            (0u64, 6)
        } else {
            return Err(CoreError::InvalidInput(
                "invalid FLAC UTF-8 coded number".to_string(),
            ));
        };
        for _ in 0..extra {
            let cont = self.read_byte()?;
            if (cont & 0xC0) != 0x80 {
                return Err(CoreError::InvalidInput(
                    "invalid FLAC UTF-8 continuation".to_string(),
                ));
            }
            val = (val << 6) | u64::from(cont & 0x3F);
        }
        Ok(val)
    }

    #[inline]
    fn has_remaining(&self) -> bool {
        self.bits > 0 || self.byte_pos < self.data.len()
    }
}

// ---- BitWriter (MSB-first) ----

struct BitWriter {
    buf: Vec<u8>,
    cur: u8,
    bits: u8, // 0..8
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bit(&mut self, bit: u8) {
        self.cur = (self.cur << 1) | (bit & 1);
        self.bits += 1;
        if self.bits == 8 {
            self.buf.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn write_u64(&mut self, val: u64, count: u8) {
        for i in (0..count).rev() {
            self.write_bit(((val >> i) & 1) as u8);
        }
    }

    fn write_i64(&mut self, val: i64, count: u8) {
        let mask = if count == 64 {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        self.write_u64((val as u64) & mask, count);
    }

    fn write_unary(&mut self, zeros: u64) {
        for _ in 0..zeros {
            self.write_bit(0);
        }
        self.write_bit(1);
    }

    fn align_to_byte(&mut self) {
        if self.bits != 0 {
            self.cur <<= 8 - self.bits;
            self.buf.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn write_utf8_u64(&mut self, val: u64) {
        if val <= 0x7F {
            self.write_u64(val, 8);
        } else if val <= 0x7FF {
            self.write_u64(0xC0 | (val >> 6), 8);
            self.write_u64(0x80 | (val & 0x3F), 8);
        } else if val <= 0xFFFF {
            self.write_u64(0xE0 | (val >> 12), 8);
            self.write_u64(0x80 | ((val >> 6) & 0x3F), 8);
            self.write_u64(0x80 | (val & 0x3F), 8);
        } else if val <= 0x1F_FFFF {
            self.write_u64(0xF0 | (val >> 18), 8);
            self.write_u64(0x80 | ((val >> 12) & 0x3F), 8);
            self.write_u64(0x80 | ((val >> 6) & 0x3F), 8);
            self.write_u64(0x80 | (val & 0x3F), 8);
        } else {
            self.write_u64(0xF8 | (val >> 24), 8);
            self.write_u64(0x80 | ((val >> 18) & 0x3F), 8);
            self.write_u64(0x80 | ((val >> 12) & 0x3F), 8);
            self.write_u64(0x80 | ((val >> 6) & 0x3F), 8);
            self.write_u64(0x80 | (val & 0x3F), 8);
        }
    }
}

#[derive(Debug, Clone)]
struct StreamInfo {
    sample_rate: u32,
    channels: u32,
    bits_per_sample: u32,
    total_frames: u64,
}

fn parse_streaminfo(data: &[u8]) -> Result<StreamInfo> {
    if data.len() < 34 {
        return Err(CoreError::InvalidInput(
            "FLAC STREAMINFO block shorter than 34 bytes".to_string(),
        ));
    }
    let sr = (u32::from(data[10]) << 12) | (u32::from(data[11]) << 4) | (u32::from(data[12]) >> 4);
    let channels = u32::from((data[12] >> 1) & 0x07) + 1;
    let bps = ((u32::from(data[12] & 0x01) << 4) | u32::from(data[13] >> 4)) + 1;
    let total_frames = (u64::from(data[13] & 0x0F) << 32)
        | (u64::from(data[14]) << 24)
        | (u64::from(data[15]) << 16)
        | (u64::from(data[16]) << 8)
        | u64::from(data[17]);

    let _ = AudioFormat::try_new(sr, channels)?;
    if !(4..=32).contains(&bps) {
        return Err(CoreError::InvalidInput(format!(
            "invalid FLAC bits per sample: {bps}"
        )));
    }
    Ok(StreamInfo {
        sample_rate: sr,
        channels,
        bits_per_sample: bps,
        total_frames,
    })
}

fn parse_vorbis_comment(data: &[u8], out: &mut Vec<(String, String)>) {
    if data.len() < 8 {
        return;
    }
    let vendor_len = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    let mut pos = match 4usize.checked_add(vendor_len) {
        Some(p) => p,
        None => return,
    };
    let count_slice = match data.get(pos..pos.saturating_add(4)) {
        Some(s) => s,
        None => return,
    };
    let count = u32::from_le_bytes([
        count_slice[0],
        count_slice[1],
        count_slice[2],
        count_slice[3],
    ]) as usize;
    pos = pos.saturating_add(4);
    for _ in 0..count.min(256) {
        let len_slice = match data.get(pos..pos.saturating_add(4)) {
            Some(s) => s,
            None => break,
        };
        let len =
            u32::from_le_bytes([len_slice[0], len_slice[1], len_slice[2], len_slice[3]]) as usize;
        pos = pos.saturating_add(4);
        let entry = match data.get(pos..pos.saturating_add(len)) {
            Some(s) => s,
            None => break,
        };
        pos = pos.saturating_add(len);
        if let Ok(text) = std::str::from_utf8(entry) {
            if let Some(eq) = text.find('=') {
                out.push((text[..eq].to_string(), text[eq + 1..].to_string()));
            }
        }
    }
}

fn parse_flac_metadata(bytes: &[u8]) -> Result<(AudioMetadata, StreamInfo, usize)> {
    if bytes.len() < 4 || &bytes[0..4] != b"fLaC" {
        return Err(CoreError::InvalidInput(
            "missing fLaC signature".to_string(),
        ));
    }
    let mut pos = 4usize;
    let mut streaminfo: Option<StreamInfo> = None;
    let mut annotations = Vec::new();
    let mut blocks = 0usize;

    loop {
        blocks += 1;
        if blocks > MAX_META_BLOCKS {
            return Err(CoreError::LimitExceeded(
                "FLAC exceeds maximum metadata block count".to_string(),
            ));
        }
        let hdr = bytes
            .get(pos..pos.saturating_add(4))
            .ok_or_else(|| CoreError::InvalidInput("truncated FLAC metadata header".to_string()))?;
        let is_last = (hdr[0] & 0x80) != 0;
        let block_type = hdr[0] & 0x7F;
        let len =
            ((u32::from(hdr[1]) << 16) | (u32::from(hdr[2]) << 8) | u32::from(hdr[3])) as usize;
        pos = pos.saturating_add(4);
        let payload = bytes.get(pos..pos.saturating_add(len)).ok_or_else(|| {
            CoreError::InvalidInput("truncated FLAC metadata payload".to_string())
        })?;
        pos = pos.saturating_add(len);

        match block_type {
            0 => streaminfo = Some(parse_streaminfo(payload)?),
            4 => parse_vorbis_comment(payload, &mut annotations),
            _ => {}
        }
        if is_last {
            break;
        }
    }

    let si = streaminfo
        .ok_or_else(|| CoreError::InvalidInput("FLAC missing STREAMINFO block".to_string()))?;
    let meta = AudioMetadata {
        file_format: FileFormat::Flac,
        sample_rate: si.sample_rate,
        channels: si.channels,
        precision_bits: si.bits_per_sample,
        bits_per_sample: si.bits_per_sample,
        total_frames: Some(si.total_frames),
        file_size: bytes.len() as u64,
        encoding: Encoding::Flac,
        endianness: None,
        annotations,
        aiff_extra_chunks: Vec::new(),
    };
    Ok((meta, si, pos))
}

fn read_flac_bytes(path: &Path) -> Result<Vec<u8>> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    if size > MAX_FLAC_FILE_BYTES {
        return Err(CoreError::LimitExceeded(format!(
            "FLAC file too large ({size} bytes)"
        )));
    }
    let size_usize = usize::try_from(size)
        .map_err(|_| CoreError::LimitExceeded("FLAC file exceeds usize".to_string()))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(size_usize)
        .map_err(|e| CoreError::LimitExceeded(format!("FLAC alloc failed: {e}")))?;
    file.read_to_end(&mut buf)?;
    Ok(buf)
}

/// Inspects a FLAC file's metadata without decoding audio frames.
pub fn inspect_flac(path: &Path) -> Result<AudioMetadata> {
    let bytes = read_flac_bytes(path)?;
    Ok(parse_flac_metadata(&bytes)?.0)
}

fn decode_residuals(
    br: &mut BitReader<'_>,
    block_size: usize,
    predictor_order: usize,
    out: &mut [i64],
) -> Result<()> {
    let coding_method = br.read_u64(2)?;
    if coding_method > 1 {
        return Err(CoreError::InvalidInput(
            "invalid FLAC residual coding method".to_string(),
        ));
    }
    let partition_order = br.read_u64(4)? as u32;
    let num_partitions = 1usize << partition_order;
    if block_size % num_partitions != 0 {
        return Err(CoreError::InvalidInput(
            "FLAC block size not divisible by partition count".to_string(),
        ));
    }
    let param_bits = if coding_method == 0 { 4 } else { 5 };
    let escape_param = if coding_method == 0 { 15 } else { 31 };
    let base_count = block_size / num_partitions;

    let mut idx = predictor_order;
    for part in 0..num_partitions {
        let count = if part == 0 {
            base_count.checked_sub(predictor_order).ok_or_else(|| {
                CoreError::InvalidInput("FLAC partition smaller than predictor order".to_string())
            })?
        } else {
            base_count
        };
        let end = idx.saturating_add(count).min(out.len());
        let slice = &mut out[idx..end];
        let rice_param = br.read_u64(param_bits)?;
        if rice_param == escape_param {
            let raw_bits = br.read_u64(5)? as u8;
            for slot in slice.iter_mut() {
                *slot = br.read_i64(raw_bits)?;
            }
            for _ in slice.len()..count {
                let _ = br.read_i64(raw_bits)?;
            }
        } else {
            let k = rice_param as u8;
            for slot in slice.iter_mut() {
                *slot = br.read_rice_signed(k)?;
            }
            for _ in slice.len()..count {
                let _ = br.read_unary()?;
                let _ = br.read_u64(k)?;
            }
        }
        idx = idx.saturating_add(count);
    }
    Ok(())
}

fn decode_subframe_into(
    br: &mut BitReader<'_>,
    block_size: usize,
    mut bps: u8,
    samples: &mut Vec<i64>,
) -> Result<()> {
    if br.read_bit()? != 0 {
        return Err(CoreError::InvalidInput(
            "invalid FLAC subframe zero pad bit".to_string(),
        ));
    }
    let stype = br.read_u64(6)?;
    let wasted = if br.read_bit()? == 1 {
        (br.read_unary()? + 1) as u8
    } else {
        0
    };
    if wasted >= bps {
        return Err(CoreError::InvalidInput(
            "FLAC wasted bits exceed sample bit depth".to_string(),
        ));
    }
    bps -= wasted;

    samples.resize(block_size, 0);
    if stype == 0 {
        // CONSTANT
        let v = br.read_i64(bps)?;
        samples.fill(v);
    } else if stype == 1 {
        // VERBATIM
        for s in samples.iter_mut() {
            *s = br.read_i64(bps)?;
        }
    } else if (8..=12).contains(&stype) {
        // FIXED (lifted order dispatch outside hot loop)
        let order = (stype - 8) as usize;
        if order > block_size {
            return Err(CoreError::InvalidInput(
                "FLAC fixed order exceeds block size".to_string(),
            ));
        }
        for slot in samples.iter_mut().take(order) {
            *slot = br.read_i64(bps)?;
        }
        decode_residuals(br, block_size, order, samples)?;
        match order {
            0 => {}
            1 => {
                let mut prev = samples[0];
                for s in samples.iter_mut().skip(1) {
                    prev = s.wrapping_add(prev);
                    *s = prev;
                }
            }
            2 => {
                let mut s1 = samples[1];
                let mut s2 = samples[0];
                for s in samples.iter_mut().skip(2) {
                    let cur = s.wrapping_add(s1.wrapping_mul(2).wrapping_sub(s2));
                    *s = cur;
                    s2 = s1;
                    s1 = cur;
                }
            }
            3 => {
                let mut s1 = samples[2];
                let mut s2 = samples[1];
                let mut s3 = samples[0];
                for s in samples.iter_mut().skip(3) {
                    let pred = s1
                        .wrapping_mul(3)
                        .wrapping_sub(s2.wrapping_mul(3))
                        .wrapping_add(s3);
                    let cur = s.wrapping_add(pred);
                    *s = cur;
                    s3 = s2;
                    s2 = s1;
                    s1 = cur;
                }
            }
            4 => {
                let mut s1 = samples[3];
                let mut s2 = samples[2];
                let mut s3 = samples[1];
                let mut s4 = samples[0];
                for s in samples.iter_mut().skip(4) {
                    let pred = s1
                        .wrapping_mul(4)
                        .wrapping_sub(s2.wrapping_mul(6))
                        .wrapping_add(s3.wrapping_mul(4))
                        .wrapping_sub(s4);
                    let cur = s.wrapping_add(pred);
                    *s = cur;
                    s4 = s3;
                    s3 = s2;
                    s2 = s1;
                    s1 = cur;
                }
            }
            _ => {}
        }
    } else if stype >= 32 {
        // LPC (order is always 1..=32 because stype is 6 bits)
        let order = (stype - 31) as usize;
        if order > block_size || order > 32 {
            return Err(CoreError::InvalidInput(
                "FLAC LPC order exceeds block size".to_string(),
            ));
        }
        for slot in samples.iter_mut().take(order) {
            *slot = br.read_i64(bps)?;
        }
        let qlp_prec = (br.read_u64(4)? + 1) as u8;
        if qlp_prec == 16 {
            return Err(CoreError::InvalidInput(
                "invalid FLAC qlp precision 16".to_string(),
            ));
        }
        let qlp_shift = br.read_i64(5)? as i32;
        let mut coeffs = [0i64; 32];
        for c in coeffs.iter_mut().take(order) {
            *c = br.read_i64(qlp_prec)?;
        }
        decode_residuals(br, block_size, order, samples)?;

        // Fast i64 path for all <= 25-bit subframes (covers 8/16/24-bit + mid-side stereo):
        // max |sum| <= 32 * 2^15 * 2^25 = 2^45 << i64::MAX (2^63 - 1).
        if bps <= 25 && qlp_shift >= 0 {
            let shift = qlp_shift as u32;
            let c_slice = &coeffs[..order];
            for i in order..block_size {
                let mut sum = 0i64;
                let mut j = 0usize;
                while j + 4 <= order {
                    sum = sum
                        .wrapping_add(c_slice[j].wrapping_mul(samples[i - 1 - j]))
                        .wrapping_add(c_slice[j + 1].wrapping_mul(samples[i - 2 - j]))
                        .wrapping_add(c_slice[j + 2].wrapping_mul(samples[i - 3 - j]))
                        .wrapping_add(c_slice[j + 3].wrapping_mul(samples[i - 4 - j]));
                    j += 4;
                }
                while j < order {
                    sum = sum.wrapping_add(c_slice[j].wrapping_mul(samples[i - 1 - j]));
                    j += 1;
                }
                samples[i] = samples[i].wrapping_add(sum >> shift);
            }
        } else {
            for i in order..block_size {
                let mut sum = 0i128;
                for (j, &coeff) in coeffs.iter().take(order).enumerate() {
                    sum += i128::from(coeff) * i128::from(samples[i - 1 - j]);
                }
                let pred = if qlp_shift >= 0 {
                    (sum >> qlp_shift) as i64
                } else {
                    (sum << (-qlp_shift)) as i64
                };
                samples[i] = samples[i].wrapping_add(pred);
            }
        }
    } else {
        return Err(CoreError::InvalidInput(format!(
            "reserved FLAC subframe type: {stype}"
        )));
    }

    if wasted > 0 {
        for s in samples.iter_mut() {
            *s <<= wasted;
        }
    }
    Ok(())
}

/// Inspects an in-memory FLAC byte slice.
pub fn inspect_flac_bytes(bytes: &[u8]) -> Result<AudioMetadata> {
    let (meta, _, _) = parse_flac_metadata(bytes)?;
    Ok(meta)
}

/// Decodes a FLAC file into the unified `f64` pipeline buffer.
pub fn decode_flac(path: &Path) -> Result<(AudioMetadata, AudioBuffer)> {
    let bytes = read_flac_bytes(path)?;
    decode_flac_bytes(&bytes)
}

fn decode_flac_frame_into(
    br: &mut BitReader<'_>,
    si: &StreamInfo,
    ch_data: &mut [Vec<i64>],
) -> Result<(usize, u8)> {
    let sync = br.read_u64(14)?;
    if sync != 0x3FFE {
        return Err(CoreError::InvalidInput(format!(
            "invalid FLAC frame sync code: 0x{sync:04x}"
        )));
    }
    let _reserved = br.read_bit()?;
    let _blocking = br.read_bit()?;
    let bs_code = br.read_u64(4)?;
    let sr_code = br.read_u64(4)?;
    let ch_assign = br.read_u64(4)?;
    let bps_code = br.read_u64(3)?;
    let _res2 = br.read_bit()?;
    let _frame_or_sample_num = br.read_utf8_u64()?;

    let block_size: usize = match bs_code {
        1 => 192,
        2..=5 => 576 << (bs_code - 2),
        6 => (br.read_u64(8)? + 1) as usize,
        7 => (br.read_u64(16)? + 1) as usize,
        8..=15 => 256 << (bs_code - 8),
        _ => {
            return Err(CoreError::InvalidInput(
                "reserved FLAC block size code".to_string(),
            ));
        }
    };
    match sr_code {
        12 => {
            let _ = br.read_u64(8)?;
        }
        13 | 14 => {
            let _ = br.read_u64(16)?;
        }
        15 => {
            return Err(CoreError::InvalidInput(
                "invalid FLAC sample rate code 15".to_string(),
            ));
        }
        _ => {}
    }
    let _hdr_crc = br.read_u64(8)?;

    let frame_bps: u8 = match bps_code {
        0 => si.bits_per_sample as u8,
        1 => 8,
        2 => 12,
        4 => 16,
        5 => 20,
        6 => 24,
        7 => 32,
        _ => {
            return Err(CoreError::InvalidInput(
                "reserved FLAC sample size code".to_string(),
            ));
        }
    };

    let (channels, mode) = match ch_assign {
        0..=7 => ((ch_assign + 1) as usize, 0u8),
        8 => (2, 1),  // left/side
        9 => (2, 2),  // right/side
        10 => (2, 3), // mid/side
        _ => {
            return Err(CoreError::InvalidInput(
                "reserved FLAC channel assignment".to_string(),
            ));
        }
    };
    if channels != si.channels as usize || channels > ch_data.len() {
        return Err(CoreError::InvalidInput(
            "FLAC frame channel count mismatch".to_string(),
        ));
    }

    for (ch, buf) in ch_data.iter_mut().take(channels).enumerate() {
        let sub_bps = match (mode, ch) {
            (1, 1) | (2, 0) | (3, 1) => frame_bps + 1,
            _ => frame_bps,
        };
        decode_subframe_into(br, block_size, sub_bps, buf)?;
    }

    br.align_to_byte();
    let _frame_crc = br.read_u64(16)?;

    if mode == 1 {
        let (left_slice, right_slice) = ch_data.split_at_mut(1);
        let left = &left_slice[0][..block_size];
        let side = &mut right_slice[0][..block_size];
        for (s, &l) in side.iter_mut().zip(left.iter()) {
            *s = l - *s;
        }
    } else if mode == 2 {
        let (left_slice, right_slice) = ch_data.split_at_mut(1);
        let side = &mut left_slice[0][..block_size];
        let right = &right_slice[0][..block_size];
        for (s, &r) in side.iter_mut().zip(right.iter()) {
            *s += r;
        }
    } else if mode == 3 {
        let (left_slice, right_slice) = ch_data.split_at_mut(1);
        let mid_buf = &mut left_slice[0][..block_size];
        let side_buf = &mut right_slice[0][..block_size];
        for (m, s) in mid_buf.iter_mut().zip(side_buf.iter_mut()) {
            let side = *s;
            let mid = (*m << 1) | (side & 1);
            *m = (mid + side) >> 1;
            *s = (mid - side) >> 1;
        }
    }

    Ok((block_size, frame_bps))
}

/// Decodes an in-memory FLAC byte slice into the unified `f64` pipeline buffer.
pub fn decode_flac_bytes(bytes: &[u8]) -> Result<(AudioMetadata, AudioBuffer)> {
    let (meta, si, audio_start) = parse_flac_metadata(bytes)?;
    let channels = si.channels as usize;
    let mut br = BitReader::new(&bytes[audio_start..]);
    let mut out_samples = Vec::new();
    let expected_total = usize::try_from(si.total_frames.saturating_mul(u64::from(si.channels)))
        .unwrap_or(0)
        .min(MAX_BUFFER_SAMPLES);
    if expected_total > 0 {
        let _ = out_samples.try_reserve(expected_total);
    }

    let mut ch_data: Vec<Vec<i64>> = (0..channels).map(|_| Vec::with_capacity(4096)).collect();

    while br.has_remaining() {
        let (block_size, frame_bps) = decode_flac_frame_into(&mut br, &si, &mut ch_data)?;

        if out_samples.len().saturating_add(block_size * channels) > MAX_BUFFER_SAMPLES {
            return Err(CoreError::LimitExceeded(
                "FLAC decoded audio exceeds memory limit".to_string(),
            ));
        }
        let inv_scale = 1.0_f64 / ((1u64 << (u32::from(frame_bps) - 1)) as f64);
        if channels == 1 {
            for &s in &ch_data[0][..block_size] {
                out_samples.push((s as f64) * inv_scale);
            }
        } else if channels == 2 {
            let c0 = &ch_data[0][..block_size];
            let c1 = &ch_data[1][..block_size];
            for (&l, &r) in c0.iter().zip(c1.iter()) {
                out_samples.push((l as f64) * inv_scale);
                out_samples.push((r as f64) * inv_scale);
            }
        } else {
            for i in 0..block_size {
                for c in ch_data.iter().take(channels) {
                    out_samples.push(signed_pcm_to_f64(c[i] as i32, u32::from(frame_bps)));
                }
            }
        }
    }

    let fmt = AudioFormat::try_new(si.sample_rate, si.channels)?;
    Ok((meta, AudioBuffer::from_interleaved(fmt, out_samples)?))
}

fn is_valid_flac_frame_header(data: &[u8], pos: usize, si: &StreamInfo) -> bool {
    if pos + 7 > data.len() {
        return false;
    }
    if data[pos] != 0xFF || (data[pos + 1] & 0xFE) != 0xF8 {
        return false;
    }
    let bs_code = (data[pos + 2] >> 4) & 0x0F;
    let sr_code = data[pos + 2] & 0x0F;
    let ch_assign = (data[pos + 3] >> 4) & 0x0F;
    let bps_code = (data[pos + 3] >> 1) & 0x07;
    let res2 = data[pos + 3] & 1;

    if bs_code == 0 || sr_code == 15 || bps_code == 3 || res2 != 0 {
        return false;
    }
    let channels = match ch_assign {
        0..=7 => (ch_assign + 1) as u32,
        8..=10 => 2,
        _ => return false,
    };
    if channels != si.channels {
        return false;
    }

    let mut p = pos + 4;
    let b0 = data[p];
    let extra = if (b0 & 0x80) == 0 {
        0usize
    } else if (b0 & 0xE0) == 0xC0 {
        1
    } else if (b0 & 0xF0) == 0xE0 {
        2
    } else if (b0 & 0xF8) == 0xF0 {
        3
    } else if (b0 & 0xFC) == 0xF8 {
        4
    } else if (b0 & 0xFE) == 0xFC {
        5
    } else if b0 == 0xFE {
        6
    } else {
        return false;
    };
    if p + 1 + extra >= data.len() {
        return false;
    }
    for i in 1..=extra {
        if (data[p + i] & 0xC0) != 0x80 {
            return false;
        }
    }
    p += 1 + extra;

    if bs_code == 6 {
        p += 1;
    } else if bs_code == 7 {
        p += 2;
    }
    if sr_code == 12 {
        p += 1;
    } else if sr_code == 13 || sr_code == 14 {
        p += 2;
    }
    if p >= data.len() {
        return false;
    }
    crc8(&data[pos..p]) == data[p]
}

fn push_flac_frame_f32(
    ch_data: &[Vec<i64>],
    channels: usize,
    lo: usize,
    hi: usize,
    frame_bps: u8,
    mono: bool,
    out: &mut Vec<f32>,
) {
    let inv_scale = 1.0_f32 / ((1u64 << (u32::from(frame_bps) - 1)) as f32);
    if mono && channels == 2 {
        let c0 = &ch_data[0][lo..hi];
        let c1 = &ch_data[1][lo..hi];
        let half_scale = inv_scale * 0.5_f32;
        for (&l, &r) in c0.iter().zip(c1.iter()) {
            out.push(((l + r) as f32) * half_scale);
        }
    } else if mono && channels > 1 {
        let ch_scale = inv_scale / (channels as f32);
        for i in lo..hi {
            let mut acc = 0i64;
            for c in ch_data.iter().take(channels) {
                acc = acc.wrapping_add(c[i]);
            }
            out.push((acc as f32) * ch_scale);
        }
    } else if channels == 1 {
        for &s in &ch_data[0][lo..hi] {
            out.push((s as f32) * inv_scale);
        }
    } else if channels == 2 {
        let c0 = &ch_data[0][lo..hi];
        let c1 = &ch_data[1][lo..hi];
        for (&l, &r) in c0.iter().zip(c1.iter()) {
            out.push((l as f32) * inv_scale);
            out.push((r as f32) * inv_scale);
        }
    } else {
        for i in lo..hi {
            for c in ch_data.iter().take(channels) {
                out.push((c[i] as f32) * inv_scale);
            }
        }
    }
}

/// Airtight parallel FLAC frame decoder for full-file `f32` decodes.
fn try_decode_flac_parallel_f32(audio: &[u8], si: &StreamInfo, mono: bool) -> Option<Vec<f32>> {
    if audio.len() < 131_072 {
        return None;
    }
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .clamp(1, 8);
    if workers < 2 {
        return None;
    }

    let mut splits = Vec::with_capacity(workers + 1);
    splits.push(0usize);
    for w in 1..workers {
        let target = audio.len() * w / workers;
        let search_start = target.max(*splits.last().unwrap_or(&0) + 16);
        let search_end = (audio.len() * (w + 1) / workers).min(audio.len().saturating_sub(8));
        if search_start >= search_end {
            continue;
        }
        let mut found = None;
        let mut p = search_start;
        while p < search_end {
            if audio[p] == 0xFF
                && (audio[p + 1] & 0xFE) == 0xF8
                && is_valid_flac_frame_header(audio, p, si)
            {
                found = Some(p);
                break;
            }
            p += 1;
        }
        if let Some(pos) = found {
            splits.push(pos);
        }
    }
    splits.push(audio.len());
    if splits.len() < 3 {
        return None;
    }

    let channels = si.channels as usize;
    let out_channels = if mono { 1 } else { channels };
    let num_chunks = splits.len() - 1;
    let mut results: Vec<Option<(usize, Vec<f32>)>> = (0..num_chunks).map(|_| None).collect();

    std::thread::scope(|scope| {
        for (w, slot) in results.iter_mut().enumerate() {
            let chunk = &audio[splits[w]..splits[w + 1]];
            let verify_first_crc16 = w > 0;
            scope.spawn(move || {
                let mut br = BitReader::new(chunk);
                let mut ch_data: Vec<Vec<i64>> =
                    (0..channels).map(|_| Vec::with_capacity(4096)).collect();
                let mut local_out = Vec::with_capacity(chunk.len() * out_channels);
                let mut local_frames = 0usize;
                let mut first = true;

                while br.has_remaining() {
                    let frame_start = br.consumed_bytes();
                    let Ok((block_size, frame_bps)) =
                        decode_flac_frame_into(&mut br, si, &mut ch_data)
                    else {
                        return;
                    };
                    if first && verify_first_crc16 {
                        let frame_end = br.consumed_bytes();
                        if frame_end < frame_start + 2 || frame_end > chunk.len() {
                            return;
                        }
                        let expected_crc =
                            u16::from_be_bytes([chunk[frame_end - 2], chunk[frame_end - 1]]);
                        if crc16(&chunk[frame_start..frame_end - 2]) != expected_crc {
                            return;
                        }
                        first = false;
                    }
                    push_flac_frame_f32(
                        &ch_data,
                        channels,
                        0,
                        block_size,
                        frame_bps,
                        mono,
                        &mut local_out,
                    );
                    local_frames = local_frames.saturating_add(block_size);
                    if local_out.len() > MAX_BUFFER_SAMPLES {
                        return;
                    }
                }
                if br.consumed_bytes() != chunk.len() {
                    return;
                }
                *slot = Some((local_frames, local_out));
            });
        }
    });

    let mut total_frames = 0u64;
    let mut total_samples = 0usize;
    for item in &results {
        let (f, v) = item.as_ref()?;
        total_frames = total_frames.saturating_add(*f as u64);
        total_samples = total_samples.checked_add(v.len())?;
    }
    if total_samples > MAX_BUFFER_SAMPLES {
        return None;
    }
    if si.total_frames > 0 && total_frames != si.total_frames {
        return None;
    }

    let mut out = Vec::new();
    out.try_reserve_exact(total_samples).ok()?;
    for item in results {
        let (_, v) = item?;
        out.extend_from_slice(&v);
    }
    Some(out)
}

/// Frame-by-frame streaming FLAC decoder yielding interleaved `f32` samples without
/// materializing the entire decoded PCM buffer upfront.
pub struct FlacStreamDecoder {
    bytes: Vec<u8>,
    si: StreamInfo,
    byte_pos: usize,
    ch_data: Vec<Vec<i64>>,
    mono: bool,
    pending: Vec<f32>,
    pending_pos: usize,
}

impl FlacStreamDecoder {
    /// Opens a FLAC file for frame-by-frame `f32` streaming.
    pub fn open(path: &Path, mono: bool) -> Result<Self> {
        let bytes = read_flac_bytes(path)?;
        let (_, si, audio_start) = parse_flac_metadata(&bytes)?;
        let channels = si.channels as usize;
        Ok(Self {
            bytes,
            si,
            byte_pos: audio_start,
            ch_data: (0..channels).map(|_| Vec::with_capacity(4096)).collect(),
            mono,
            pending: Vec::new(),
            pending_pos: 0,
        })
    }

    #[must_use]
    pub fn input_format(&self) -> AudioFormat {
        AudioFormat {
            sample_rate: self.si.sample_rate,
            channels: self.si.channels,
        }
    }

    #[must_use]
    pub fn output_channels(&self) -> usize {
        if self.mono {
            1
        } else {
            self.si.channels as usize
        }
    }

    /// Reads up to `max_frames` interleaved `f32` frames into `out`, returning frames written.
    pub fn read_frames_into(&mut self, max_frames: usize, out: &mut Vec<f32>) -> Result<usize> {
        let out_ch = self.output_channels();
        let channels = self.si.channels as usize;
        let mut collected = 0usize;

        while collected < max_frames {
            if self.pending_pos < self.pending.len() {
                let avail_frames = (self.pending.len() - self.pending_pos) / out_ch;
                let take = avail_frames.min(max_frames - collected);
                let end = self.pending_pos + take * out_ch;
                out.extend_from_slice(&self.pending[self.pending_pos..end]);
                self.pending_pos = end;
                collected += take;
                continue;
            }
            if self.byte_pos >= self.bytes.len() {
                break;
            }
            self.pending.clear();
            self.pending_pos = 0;
            let mut br = BitReader::new(&self.bytes[self.byte_pos..]);
            if !br.has_remaining() {
                break;
            }
            let (block_size, frame_bps) =
                decode_flac_frame_into(&mut br, &self.si, &mut self.ch_data)?;
            let consumed = br.consumed_bytes();
            if consumed == 0 {
                break;
            }
            self.byte_pos = self.byte_pos.saturating_add(consumed);
            push_flac_frame_f32(
                &self.ch_data,
                channels,
                0,
                block_size,
                frame_bps,
                self.mono,
                &mut self.pending,
            );
        }
        Ok(collected)
    }
}

/// Fast `f32` FLAC decoder for AI/Python workloads with fused stereo-to-mono downmixing,
/// multi-threaded full-file decoding, and optional `(offset_secs, duration_secs)` slicing.
///
/// Returns `Ok(None)` if `path` is not a FLAC file.
pub fn decode_flac_slice_f32(
    path: &Path,
    opts: &FileFormatOptions,
    offset_secs: f64,
    duration_secs: Option<f64>,
    mono: bool,
) -> Result<Option<(AudioFormat, Vec<f32>)>> {
    let fmt_kind = crate::codec::resolve_input_format(path, opts)?;
    if fmt_kind != FileFormat::Flac {
        return Ok(None);
    }
    if !offset_secs.is_finite() || offset_secs < 0.0 {
        return Err(CoreError::InvalidInput(format!(
            "offset must be finite and >= 0, got {offset_secs}"
        )));
    }
    if let Some(dur) = duration_secs {
        if !dur.is_finite() || dur < 0.0 {
            return Err(CoreError::InvalidInput(format!(
                "duration must be finite and >= 0, got {dur}"
            )));
        }
    }

    let bytes = read_flac_bytes(path)?;
    let (_, si, audio_start) = parse_flac_metadata(&bytes)?;
    let channels = si.channels as usize;
    let out_channels = if mono { 1 } else { channels };
    let out_fmt = AudioFormat::try_new(si.sample_rate, out_channels as u32)?;

    if offset_secs == 0.0 && duration_secs.is_none() {
        if let Some(par_out) = try_decode_flac_parallel_f32(&bytes[audio_start..], &si, mono) {
            return Ok(Some((out_fmt, par_out)));
        }
    }

    let start_frame = (offset_secs * f64::from(si.sample_rate)).round() as usize;
    let end_frame = duration_secs
        .map(|d| start_frame.saturating_add((d * f64::from(si.sample_rate)).round() as usize))
        .unwrap_or(usize::MAX);

    let total_est = usize::try_from(si.total_frames).unwrap_or(0);
    let wanted_frames = if end_frame == usize::MAX {
        total_est.saturating_sub(start_frame)
    } else {
        end_frame.saturating_sub(start_frame).min(total_est)
    };
    let mut out = Vec::new();
    let reserve_samples = wanted_frames
        .saturating_mul(out_channels)
        .min(MAX_BUFFER_SAMPLES);
    if reserve_samples > 0 {
        let _ = out.try_reserve(reserve_samples);
    }

    let mut br = BitReader::new(&bytes[audio_start..]);
    let mut ch_data: Vec<Vec<i64>> = (0..channels).map(|_| Vec::with_capacity(4096)).collect();
    let mut cur_frame = 0usize;

    while br.has_remaining() && cur_frame < end_frame {
        let (block_size, frame_bps) = decode_flac_frame_into(&mut br, &si, &mut ch_data)?;
        let frame_end = cur_frame.saturating_add(block_size);

        if frame_end > start_frame {
            let lo = start_frame.saturating_sub(cur_frame);
            let hi = end_frame.min(frame_end).saturating_sub(cur_frame);
            let count = hi.saturating_sub(lo);
            if count > 0 {
                if out.len().saturating_add(count * out_channels) > MAX_BUFFER_SAMPLES {
                    return Err(CoreError::LimitExceeded(
                        "FLAC decoded audio exceeds memory limit".to_string(),
                    ));
                }
                push_flac_frame_f32(&ch_data, channels, lo, hi, frame_bps, mono, &mut out);
            }
        }
        cur_frame = frame_end;
    }

    Ok(Some((out_fmt, out)))
}

fn encode_rice_residuals(bw: &mut BitWriter, residuals: &[i64]) {
    // Choose optimal single-partition Rice parameter k in 0..=14
    let mut best_k = 0u8;
    let mut best_bits = u64::MAX;
    for k in 0u8..=14 {
        let mut total = 0u64;
        for &r in residuals {
            let folded = if r >= 0 {
                (r as u64) << 1
            } else {
                (((-r - 1) as u64) << 1) | 1
            };
            total += (folded >> k) + 1 + u64::from(k);
        }
        if total < best_bits {
            best_bits = total;
            best_k = k;
        }
    }
    bw.write_u64(0, 2); // Rice coding (4-bit param)
    bw.write_u64(0, 4); // partition order 0 (1 partition)
    bw.write_u64(u64::from(best_k), 4);
    for &r in residuals {
        let folded = if r >= 0 {
            (r as u64) << 1
        } else {
            (((-r - 1) as u64) << 1) | 1
        };
        let q = folded >> best_k;
        let rem = folded & ((1u64 << best_k) - 1);
        bw.write_unary(q);
        bw.write_u64(rem, best_k);
    }
}

fn encode_subframe(bw: &mut BitWriter, samples: &[i64], bps: u8) {
    if samples.is_empty() {
        return;
    }
    let all_same = samples.iter().all(|&s| s == samples[0]);
    if all_same {
        bw.write_bit(0); // zero pad
        bw.write_u64(0, 6); // CONSTANT
        bw.write_bit(0); // no wasted bits
        bw.write_i64(samples[0], bps);
        return;
    }
    // Try FIXED order 1 if enough samples and residual magnitudes fit safely
    if samples.len() > 2 && samples.iter().all(|&s| s.abs() < (1i64 << 30)) {
        let mut res = Vec::with_capacity(samples.len() - 1);
        let mut ok = true;
        for i in 1..samples.len() {
            let d = samples[i] - samples[i - 1];
            if d.abs() > 1_000_000 {
                ok = false;
                break;
            }
            res.push(d);
        }
        if ok {
            let mut trial = BitWriter::new();
            trial.write_bit(0);
            trial.write_u64(9, 6); // FIXED order 1
            trial.write_bit(0); // no wasted bits
            trial.write_i64(samples[0], bps);
            encode_rice_residuals(&mut trial, &res);
            let verbatim_bits = 8 + samples.len() * usize::from(bps);
            let fixed_bits = trial.buf.len() * 8 + usize::from(trial.bits);
            if fixed_bits < verbatim_bits {
                // replay into bw directly
                bw.write_bit(0);
                bw.write_u64(9, 6);
                bw.write_bit(0);
                bw.write_i64(samples[0], bps);
                encode_rice_residuals(bw, &res);
                return;
            }
        }
    }
    // Fallback: VERBATIM (guaranteed exact and tiny complexity)
    bw.write_bit(0);
    bw.write_u64(1, 6);
    bw.write_bit(0);
    for &s in samples {
        bw.write_i64(s, bps);
    }
}

/// Encodes an `AudioBuffer` into a valid, lossless, libFLAC-compatible FLAC file.
pub fn encode_flac(path: &Path, buffer: &AudioBuffer, opts: &FileFormatOptions) -> Result<()> {
    let file_bytes = encode_flac_bytes(buffer, opts)?;
    let mut file = File::create(path)?;
    file.write_all(&file_bytes)?;
    Ok(())
}

/// Encodes an `AudioBuffer` into an in-memory lossless FLAC byte buffer.
pub fn encode_flac_bytes(buffer: &AudioBuffer, opts: &FileFormatOptions) -> Result<Vec<u8>> {
    let bits = opts.bits_per_sample.unwrap_or(16);
    if bits != 16 && bits != 24 {
        return Err(CoreError::Unsupported(format!(
            "unsupported FLAC output bit depth: {bits} (v0.1 supports 16 and 24)"
        )));
    }
    let fmt = buffer.format();
    let channels = fmt.channels as usize;
    let total_frames = buffer.frames();
    if channels == 0 || channels > 8 {
        return Err(CoreError::Unsupported(format!(
            "FLAC supports 1..=8 channels, got {channels}"
        )));
    }

    // Quantize to integer samples and build little-endian MD5 byte stream
    let mut int_samples = Vec::with_capacity(buffer.samples().len());
    let mut md5_bytes = Vec::with_capacity(buffer.samples().len() * (bits / 8) as usize);
    for &s in buffer.samples() {
        let v = f64_to_signed_pcm(s, bits);
        int_samples.push(i64::from(v));
        if bits == 16 {
            md5_bytes.extend_from_slice(&(v as i16).to_le_bytes());
        } else {
            let b = v.to_le_bytes();
            md5_bytes.extend_from_slice(&[b[0], b[1], b[2]]);
        }
    }
    let md5 = md5_digest(&md5_bytes);

    let mut vorbis_block = Vec::new();
    if !opts.metadata_annotations.is_empty() {
        let vendor = b"unsetsox";
        let mut body = Vec::new();
        body.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
        body.extend_from_slice(vendor);
        let valid_comments: Vec<String> = opts
            .metadata_annotations
            .iter()
            .filter(|(k, v)| !k.is_empty() && !v.is_empty())
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        if let Ok(count) = u32::try_from(valid_comments.len()) {
            if count > 0 {
                body.extend_from_slice(&count.to_le_bytes());
                for comment in &valid_comments {
                    let bytes = comment.as_bytes();
                    if let Ok(len) = u32::try_from(bytes.len()) {
                        body.extend_from_slice(&len.to_le_bytes());
                        body.extend_from_slice(bytes);
                    }
                }
                if body.len() <= 0x00FF_FFFF {
                    let blen = body.len() as u32;
                    // Last metadata block (0x80) | VORBIS_COMMENT type (4) = 0x84
                    vorbis_block.push(0x84);
                    vorbis_block.push(((blen >> 16) & 0xFF) as u8);
                    vorbis_block.push(((blen >> 8) & 0xFF) as u8);
                    vorbis_block.push((blen & 0xFF) as u8);
                    vorbis_block.extend_from_slice(&body);
                }
            }
        }
    }

    let mut file_bytes = Vec::new();
    file_bytes.extend_from_slice(b"fLaC");

    // STREAMINFO (0x80 if last block, 0x00 if VORBIS_COMMENT follows; length = 34)
    let streaminfo_hdr = if vorbis_block.is_empty() { 0x80 } else { 0x00 };
    file_bytes.extend_from_slice(&[streaminfo_hdr, 0x00, 0x00, 34]);
    let min_bs = if total_frames > 0 && total_frames < DEFAULT_BLOCK_SIZE {
        total_frames as u16
    } else {
        DEFAULT_BLOCK_SIZE as u16
    };
    let max_bs = min_bs.max(DEFAULT_BLOCK_SIZE as u16);
    file_bytes.extend_from_slice(&min_bs.to_be_bytes());
    file_bytes.extend_from_slice(&max_bs.to_be_bytes());
    file_bytes.extend_from_slice(&[0, 0, 0]); // min frame size unknown
    file_bytes.extend_from_slice(&[0, 0, 0]); // max frame size unknown

    let sr = fmt.sample_rate;
    let ch_m1 = (channels - 1) as u8;
    let bps_m1 = (bits - 1) as u8;
    let tf = total_frames as u64;
    file_bytes.push((sr >> 12) as u8);
    file_bytes.push((sr >> 4) as u8);
    file_bytes.push((((sr & 0x0F) as u8) << 4) | (ch_m1 << 1) | (bps_m1 >> 4));
    file_bytes.push(((bps_m1 & 0x0F) << 4) | (((tf >> 32) & 0x0F) as u8));
    file_bytes.extend_from_slice(&(tf as u32).to_be_bytes());
    file_bytes.extend_from_slice(&md5);
    if !vorbis_block.is_empty() {
        file_bytes.extend_from_slice(&vorbis_block);
    }

    let mut frame_index = 0u64;
    let mut frame_start = 0usize;
    while frame_start < total_frames {
        let bs = (total_frames - frame_start).min(DEFAULT_BLOCK_SIZE);
        let mut bw = BitWriter::new();
        bw.write_u64(0x3FFE, 14); // sync
        bw.write_bit(0); // reserved
        bw.write_bit(0); // fixed blocksize
                         // Block size code
        if bs == DEFAULT_BLOCK_SIZE {
            bw.write_u64(10, 4); // 256 << 2 = 1024
        } else {
            bw.write_u64(7, 4); // 16-bit bs - 1 at end of header
        }
        // Sample rate code: 0 = read from STREAMINFO
        bw.write_u64(0, 4);
        // Channel assignment: independent
        bw.write_u64((channels - 1) as u64, 4);
        // Sample size code: 0 = read from STREAMINFO
        bw.write_u64(0, 3);
        bw.write_bit(0); // reserved
        bw.write_utf8_u64(frame_index);
        if bs != DEFAULT_BLOCK_SIZE {
            bw.write_u64((bs - 1) as u64, 16);
        }
        bw.align_to_byte();
        let hdr_crc = crc8(&bw.buf);
        bw.write_u64(u64::from(hdr_crc), 8);

        for ch in 0..channels {
            let mut ch_samples = Vec::with_capacity(bs);
            for f in 0..bs {
                ch_samples.push(int_samples[(frame_start + f) * channels + ch]);
            }
            encode_subframe(&mut bw, &ch_samples, bits as u8);
        }
        bw.align_to_byte();
        let frame_crc = crc16(&bw.buf);
        bw.buf.extend_from_slice(&frame_crc.to_be_bytes());
        file_bytes.extend_from_slice(&bw.buf);

        frame_start += bs;
        frame_index += 1;
    }

    Ok(file_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_flac_slice_f32_matches_decode_flac_and_mono_slice() {
        let sr = 16_000_u32;
        let frames = 4096usize;
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = (i as f64) / f64::from(sr);
            let l = 0.5 * (2.0 * std::f64::consts::PI * 440.0 * t).sin();
            let r = 0.25 * (2.0 * std::f64::consts::PI * 880.0 * t).sin();
            samples.push(l);
            samples.push(r);
        }
        let fmt = AudioFormat::try_new(sr, 2).ok();
        assert!(fmt.is_some());
        let Some(fmt) = fmt else { return };
        let buf = AudioBuffer::from_interleaved(fmt, samples).ok();
        assert!(buf.is_some());
        let Some(buf) = buf else { return };

        let tmp = std::env::temp_dir().join("unsetsox_test_flac_slice_f32.flac");
        let opts = FileFormatOptions::default();
        assert!(encode_flac(&tmp, &buf, &opts).is_ok());

        let decoded_full = decode_flac(&tmp).ok();
        let fast_full = decode_flac_slice_f32(&tmp, &opts, 0.0, None, false)
            .ok()
            .flatten();
        assert!(decoded_full.is_some() && fast_full.is_some());
        if let (Some((_, ref_buf)), Some((fast_fmt, fast_samples))) = (decoded_full, fast_full) {
            assert_eq!(fast_fmt.sample_rate, sr);
            assert_eq!(fast_fmt.channels, 2);
            assert_eq!(fast_samples.len(), ref_buf.samples().len());
            for (&a, &b) in fast_samples.iter().zip(ref_buf.samples().iter()) {
                assert!((f64::from(a) - b).abs() < 1e-6);
            }
        }

        let mono_slice = decode_flac_slice_f32(&tmp, &opts, 0.05, Some(0.1), true)
            .ok()
            .flatten();
        assert!(mono_slice.is_some());
        if let Some((m_fmt, m_samples)) = mono_slice {
            assert_eq!(m_fmt.channels, 1);
            assert_eq!(m_samples.len(), 1600);
        }
        let _ = std::fs::remove_file(&tmp);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[allow(dead_code)]
    fn stub_format(_args: std::fmt::Arguments<'_>) -> String {
        String::new()
    }

    #[kani::proof]
    #[kani::stub(std::fmt::format, stub_format)]
    fn verify_flac_parse_streaminfo_arbitrary() {
        let buf: [u8; 34] = kani::any();
        if let Ok(info) = parse_streaminfo(&buf) {
            assert!(info.sample_rate >= 1 && info.sample_rate <= crate::format::MAX_SAMPLE_RATE);
            assert!(info.channels >= 1 && info.channels <= crate::format::MAX_CHANNELS);
            assert!(info.bits_per_sample >= 4 && info.bits_per_sample <= 32);
        }
    }

    #[kani::proof]
    #[kani::stub(std::fmt::format, stub_format)]
    fn verify_flac_parse_streaminfo_truncated() {
        let buf: [u8; 33] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= 33);
        assert!(parse_streaminfo(&buf[..len]).is_err());
    }

    #[kani::proof]
    #[kani::stub(std::fmt::format, stub_format)]
    #[kani::unwind(10)]
    fn verify_flac_bitreader_utf8_arbitrary() {
        let buf: [u8; 7] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= 7);
        let mut reader = BitReader::new(&buf[..len]);
        let _ = reader.read_utf8_u64();
    }
}
