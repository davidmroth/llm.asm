//! Self-describing delta checkpoint format and streaming chain reconstructor.
//!
//! When extending an existing prefix checkpoint from `base_depth` to `depth`,
//! the worker only copies fixed recurrent state plus the newly written KV
//! slice `[base_depth..depth)` per full-attention layer. On restore,
//! [`DeltaChainReader`] interleaves the base and delta slices back into the
//! exact byte-for-byte full snapshot layout expected by the worker.

use std::io::{self, Read, Seek, SeekFrom};
use tokio::{io::AsyncReadExt, net::UnixStream};

/// Handshake bit in the worker context word advertising `ASM_SNAP_DELTA_V1`.
pub(crate) const CAPABILITY: u32 = 1 << 29;
/// Cap delta chain length so restores stay fast and bounded.
pub(crate) const MAX_CHAIN: usize = 8;
/// Magic prefix distinguishing self-describing checkpoints from legacy raw files.
pub(crate) const MAGIC: &[u8; 8] = b"Q4SD0001";
const MAX_SLICES: usize = 256;

/// Self-describing geometry emitted by the worker for one full or delta snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SnapshotLayout {
    pub(crate) base_depth: u32,
    pub(crate) recurrent_bytes: u64,
    pub(crate) slice_lens: Vec<u64>,
    pub(crate) tail_bytes: u64,
}

impl SnapshotLayout {
    /// Total encoded header length in bytes (including `MAGIC` and `base_depth`).
    pub(crate) fn header_len(&self) -> usize {
        MAGIC.len() + 4 + 8 + 4 + self.slice_lens.len() * 8 + 8
    }

    /// Expected raw snapshot payload length following the header.
    pub(crate) fn payload_len(&self) -> io::Result<u64> {
        let mut total = self.recurrent_bytes;
        for &len in &self.slice_lens {
            total = total
                .checked_add(len)
                .ok_or_else(|| io::Error::other("delta snapshot slice length overflow"))?;
        }
        total
            .checked_add(self.tail_bytes)
            .ok_or_else(|| io::Error::other("delta snapshot payload length overflow"))
    }

    /// Encode this layout header into `out`.
    pub(crate) fn encode_header(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.base_depth.to_le_bytes());
        out.extend_from_slice(&self.recurrent_bytes.to_le_bytes());
        out.extend_from_slice(&(self.slice_lens.len() as u32).to_le_bytes());
        for &len in &self.slice_lens {
            out.extend_from_slice(&len.to_le_bytes());
        }
        out.extend_from_slice(&self.tail_bytes.to_le_bytes());
    }

    /// Read the worker's wire layout descriptor right after negotiating `base_depth`.
    pub(crate) async fn read_wire(socket: &mut UnixStream, base_depth: u32) -> io::Result<Self> {
        let recurrent_bytes = socket.read_u64_le().await?;
        let n_slices = socket.read_u32_le().await? as usize;
        if n_slices > MAX_SLICES {
            return Err(io::Error::other("delta snapshot slice count exceeds limit"));
        }
        let mut slice_lens = Vec::with_capacity(n_slices);
        for _ in 0..n_slices {
            slice_lens.push(socket.read_u64_le().await?);
        }
        let tail_bytes = socket.read_u64_le().await?;
        let layout = Self {
            base_depth,
            recurrent_bytes,
            slice_lens,
            tail_bytes,
        };
        let _ = layout.payload_len()?;
        Ok(layout)
    }

    /// Inspect a verified checkpoint stream at the start of its payload.
    ///
    /// Returns `Ok(None)` and rewinds when the stream is a legacy raw full checkpoint.
    pub(crate) fn parse_header<R: Read + Seek>(reader: &mut R) -> io::Result<Option<Self>> {
        let start = reader.stream_position()?;
        let mut magic = [0u8; 8];
        if reader.read_exact(&mut magic).is_err() || &magic != MAGIC {
            reader.seek(SeekFrom::Start(start))?;
            return Ok(None);
        }
        let base_depth = read_u32(reader)?;
        let recurrent_bytes = read_u64(reader)?;
        let n_slices = read_u32(reader)? as usize;
        if n_slices > MAX_SLICES {
            return Err(io::Error::other("corrupt delta header: too many slices"));
        }
        let mut slice_lens = Vec::with_capacity(n_slices);
        for _ in 0..n_slices {
            slice_lens.push(read_u64(reader)?);
        }
        let tail_bytes = read_u64(reader)?;
        let layout = Self {
            base_depth,
            recurrent_bytes,
            slice_lens,
            tail_bytes,
        };
        let _ = layout.payload_len()?;
        Ok(Some(layout))
    }

    /// Byte offset of `slice_idx` relative to `data_start` (start of recurrent bytes).
    fn slice_offset(&self, slice_idx: usize) -> u64 {
        let mut off = self.recurrent_bytes;
        for &len in &self.slice_lens[..slice_idx] {
            off += len;
        }
        off
    }

    /// Byte offset of `tail_data` relative to `data_start`.
    fn tail_offset(&self) -> u64 {
        self.slice_offset(self.slice_lens.len())
    }
}

/// One verified link in a checkpoint chain (full base at index 0, then deltas).
pub(crate) struct ChainLink<S> {
    pub(crate) source: S,
    pub(crate) data_start: u64,
    pub(crate) layout: SnapshotLayout,
}

#[derive(Debug, Clone, Copy)]
struct Segment {
    link: usize,
    offset: u64,
    remaining: u64,
}

/// Streams a full snapshot reconstructed from `[Full(D0), Delta(D0->D1), ..., Delta(D_{k-1}->D_k)]`.
pub(crate) struct DeltaChainReader<S> {
    links: Vec<S>,
    segments: Vec<Segment>,
    current: usize,
    positioned: bool,
}

impl<S: Read + Seek> DeltaChainReader<S> {
    /// Validate a chain from base (`base_depth == 0`) to leaf and return `(reader, total_bytes)`.
    pub(crate) fn new(chain: Vec<ChainLink<S>>) -> io::Result<(Self, u64)> {
        if chain.is_empty() || chain.len() > MAX_CHAIN {
            return Err(io::Error::other("invalid delta checkpoint chain length"));
        }
        let base = &chain[0].layout;
        if base.base_depth != 0 {
            return Err(io::Error::other("delta chain must begin with a full base"));
        }
        let n_slices = base.slice_lens.len();
        for link in &chain[1..] {
            if link.layout.base_depth == 0
                || link.layout.recurrent_bytes != base.recurrent_bytes
                || link.layout.slice_lens.len() != n_slices
                || link.layout.tail_bytes != base.tail_bytes
            {
                return Err(io::Error::other("incompatible delta checkpoint layout"));
            }
        }

        let last = chain.len() - 1;
        let mut segments = Vec::with_capacity(2 + n_slices * chain.len());
        let mut total = 0u64;

        let mut push_seg = |link: usize, offset: u64, len: u64| -> io::Result<()> {
            if len == 0 {
                return Ok(());
            }
            total = total
                .checked_add(len)
                .ok_or_else(|| io::Error::other("reconstructed snapshot length overflow"))?;
            segments.push(Segment {
                link,
                offset,
                remaining: len,
            });
            Ok(())
        };

        // 1. Recurrent state always comes from the newest link.
        push_seg(last, chain[last].data_start, chain[last].layout.recurrent_bytes)?;

        // 2. Each KV layer slice is concatenated in chronological order across the chain.
        for slice_idx in 0..n_slices {
            for (link_idx, link) in chain.iter().enumerate() {
                let off = link.data_start + link.layout.slice_offset(slice_idx);
                push_seg(link_idx, off, link.layout.slice_lens[slice_idx])?;
            }
        }

        // 3. Trailing token history comes from the newest link.
        let tail_off = chain[last].data_start + chain[last].layout.tail_offset();
        push_seg(last, tail_off, chain[last].layout.tail_bytes)?;

        let links = chain.into_iter().map(|c| c.source).collect();
        Ok((
            Self {
                links,
                segments,
                current: 0,
                positioned: false,
            },
            total,
        ))
    }
}

impl<S: Read + Seek> Read for DeltaChainReader<S> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        while self.current < self.segments.len() {
            let seg = &mut self.segments[self.current];
            if seg.remaining == 0 {
                self.current += 1;
                self.positioned = false;
                continue;
            }
            let src = &mut self.links[seg.link];
            if !self.positioned {
                src.seek(SeekFrom::Start(seg.offset))?;
                self.positioned = true;
            }
            let want = (buf.len() as u64).min(seg.remaining) as usize;
            let got = src.read(&mut buf[..want])?;
            if got == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated delta checkpoint segment",
                ));
            }
            seg.offset += got as u64;
            seg.remaining -= got as u64;
            return Ok(got);
        }
        Ok(0)
    }
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn make_link(
        base_depth: u32,
        recurrent: &[u8],
        slices: &[&[u8]],
        tail: &[u8],
    ) -> ChainLink<Cursor<Vec<u8>>> {
        let layout = SnapshotLayout {
            base_depth,
            recurrent_bytes: recurrent.len() as u64,
            slice_lens: slices.iter().map(|s| s.len() as u64).collect(),
            tail_bytes: tail.len() as u64,
        };
        let mut bytes = Vec::new();
        layout.encode_header(&mut bytes);
        let data_start = bytes.len() as u64;
        bytes.extend_from_slice(recurrent);
        for s in slices {
            bytes.extend_from_slice(s);
        }
        bytes.extend_from_slice(tail);
        ChainLink {
            source: Cursor::new(bytes),
            data_start,
            layout,
        }
    }

    #[test]
    fn header_round_trips_and_legacy_streams_return_none() {
        let layout = SnapshotLayout {
            base_depth: 512,
            recurrent_bytes: 128,
            slice_lens: vec![16, 32, 0, 64],
            tail_bytes: 16,
        };
        let mut encoded = Vec::new();
        layout.encode_header(&mut encoded);
        encoded.extend_from_slice(b"payload");
        assert_eq!(encoded.len(), layout.header_len() + 7);

        let mut cursor = Cursor::new(encoded);
        let parsed = SnapshotLayout::parse_header(&mut cursor).unwrap().unwrap();
        assert_eq!(parsed, layout);
        let mut rest = Vec::new();
        std::io::Read::read_to_end(&mut cursor, &mut rest).unwrap();
        assert_eq!(&rest, b"payload");

        let mut legacy = Cursor::new(b"legacy-raw-bytes".to_vec());
        assert!(SnapshotLayout::parse_header(&mut legacy).unwrap().is_none());
        assert_eq!(legacy.position(), 0);
    }

    #[test]
    fn delta_chain_reconstructs_exact_full_snapshot_across_arbitrary_read_sizes() {
        let base = make_link(
            0,
            b"OLD_REC!",
            &[b"K0_a", b"K1_a", b"V0_aa"],
            b"OLD_TAIL_0000000",
        );
        let d1 = make_link(
            256,
            b"MID_REC!",
            &[b"K0_b", b"K1_b", b"V0_bb"],
            b"MID_TAIL_1111111",
        );
        let d2 = make_link(
            512,
            b"NEW_REC!",
            &[b"K0_c", b"K1_c", b"V0_cc"],
            b"NEW_TAIL_2222222",
        );

        let (mut reader, total) = DeltaChainReader::new(vec![base, d1, d2]).unwrap();
        let expected = b"NEW_REC!K0_aK0_bK0_cK1_aK1_bK1_cV0_aaV0_bbV0_ccNEW_TAIL_2222222";
        assert_eq!(total, expected.len() as u64);

        // Read in tiny 3-byte chunks to exercise segment boundary splitting.
        let mut out = Vec::new();
        let mut buf = [0u8; 3];
        loop {
            let n = reader.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n]);
        }
        assert_eq!(out, expected);
    }

    #[test]
    fn rejects_delta_chain_with_non_zero_base_or_mismatched_layout() {
        let bad_base = make_link(256, b"REC", &[b"a"], b"T");
        assert!(DeltaChainReader::new(vec![bad_base]).is_err());

        let base = make_link(0, b"REC", &[b"a", b"b"], b"T");
        let mismatch = make_link(256, b"REC", &[b"c"], b"T");
        assert!(DeltaChainReader::new(vec![base, mismatch]).is_err());
    }
}
