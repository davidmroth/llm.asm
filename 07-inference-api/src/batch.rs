//! Continuous-batching configuration, slot tracking, and the Q4B1 wire codec.
//!
//! Q4B1 extends the single-slot Q4W4 binary protocol with explicit slot IDs so
//! a multi-slot worker can admit, step, cancel, and complete several sequences
//! concurrently. All bounds are validated at the framing boundary.

use std::{fmt, io};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub const Q4B1_MAGIC: &[u8; 4] = b"Q4B1";
pub const MAX_CONFIGURED_BATCH: usize = 64;
pub const MAX_BATCH_INPUT_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_TOKEN_BYTES: usize = 65_536;
pub const MAX_ERROR_BYTES: usize = 1_024;

const CMD_ADMIT: u32 = 1;
const CMD_STEP: u32 = 2;
const CMD_CANCEL: u32 = 3;

const REPLY_ADMITTED: u32 = 1;
const REPLY_PREFILL_CHUNK: u32 = 2;
const REPLY_TOKEN: u32 = 3;
const REPLY_DONE: u32 = 4;
const REPLY_ERROR: u32 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchConfig {
    pub max_batch: usize,
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self { max_batch: 1 }
    }
}

impl BatchConfig {
    /// Parse `MAX_BATCH_SIZE` from the environment, defaulting to `1`.
    pub fn from_env() -> Result<Self, BatchError> {
        match std::env::var("MAX_BATCH_SIZE") {
            Err(std::env::VarError::NotPresent) => Ok(Self::default()),
            Err(_) => Err(BatchError::InvalidMaxBatch(0)),
            Ok(raw) => {
                let parsed: usize = raw.parse().map_err(|_| BatchError::InvalidMaxBatch(0))?;
                Self::new(parsed)
            }
        }
    }

    pub fn new(max_batch: usize) -> Result<Self, BatchError> {
        if max_batch == 0 || max_batch > MAX_CONFIGURED_BATCH {
            return Err(BatchError::InvalidMaxBatch(max_batch as u32));
        }
        Ok(Self { max_batch })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BatchError {
    InvalidMagic([u8; 4]),
    InvalidMaxBatch(u32),
    InvalidSlot { slot: u32, max_batch: u32 },
    SlotOccupied(u32),
    SlotEmpty(u32),
    InvalidFrameTag(u32),
    PayloadTooLarge(usize),
    InvalidPromptCounts { prompt: u32, cached: u32, max_seq: u32 },
    InvalidUtf8,
}

impl fmt::Display for BatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic(got) => write!(f, "invalid Q4B1 magic: {got:?}"),
            Self::InvalidMaxBatch(n) => {
                write!(f, "max_batch must be in 1..={MAX_CONFIGURED_BATCH}, got {n}")
            }
            Self::InvalidSlot { slot, max_batch } => {
                write!(f, "slot {slot} out of range for max_batch {max_batch}")
            }
            Self::SlotOccupied(slot) => write!(f, "slot {slot} is already occupied"),
            Self::SlotEmpty(slot) => write!(f, "slot {slot} is not occupied"),
            Self::InvalidFrameTag(tag) => write!(f, "invalid Q4B1 frame tag {tag}"),
            Self::PayloadTooLarge(len) => write!(f, "Q4B1 payload exceeds limit: {len} bytes"),
            Self::InvalidPromptCounts {
                prompt,
                cached,
                max_seq,
            } => write!(
                f,
                "invalid prompt counts: prompt={prompt} cached={cached} max_seq={max_seq}"
            ),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 in Q4B1 error message"),
        }
    }
}

impl std::error::Error for BatchError {}

impl From<BatchError> for io::Error {
    fn from(err: BatchError) -> Self {
        io::Error::new(io::ErrorKind::InvalidData, err)
    }
}

/// Deterministic fixed-capacity slot allocator for continuous batching.
#[derive(Debug, Clone)]
pub struct SlotAllocator {
    occupied: Vec<bool>,
}

impl SlotAllocator {
    pub fn new(max_batch: usize) -> Result<Self, BatchError> {
        let cfg = BatchConfig::new(max_batch)?;
        Ok(Self {
            occupied: vec![false; cfg.max_batch],
        })
    }

    pub fn capacity(&self) -> usize {
        self.occupied.len()
    }

    pub fn active_count(&self) -> usize {
        self.occupied.iter().filter(|&&busy| busy).count()
    }

    /// Reserve the lowest free slot index, or `None` when the batch is full.
    pub fn acquire(&mut self) -> Option<usize> {
        let slot = self.occupied.iter().position(|&busy| !busy)?;
        self.occupied[slot] = true;
        Some(slot)
    }

    /// Release an occupied slot back to the pool.
    pub fn release(&mut self, slot: usize) -> Result<(), BatchError> {
        let max_batch = self.occupied.len() as u32;
        let busy = self.occupied.get_mut(slot).ok_or(BatchError::InvalidSlot {
            slot: slot as u32,
            max_batch,
        })?;
        if !*busy {
            return Err(BatchError::SlotEmpty(slot as u32));
        }
        *busy = false;
        Ok(())
    }

    /// Mark a specific slot occupied, rejecting out-of-range or double-acquire.
    pub fn mark_occupied(&mut self, slot: usize) -> Result<(), BatchError> {
        let max_batch = self.occupied.len() as u32;
        let busy = self.occupied.get_mut(slot).ok_or(BatchError::InvalidSlot {
            slot: slot as u32,
            max_batch,
        })?;
        if *busy {
            return Err(BatchError::SlotOccupied(slot as u32));
        }
        *busy = true;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Handshake {
    pub max_batch: u32,
    pub max_seq: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotGrant {
    pub slot: u32,
    pub grant_word: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    Admit {
        slot: u32,
        limit_word: u32,
        input: Vec<u8>,
    },
    Step {
        grants: Vec<SlotGrant>,
    },
    Cancel {
        slot: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reply {
    Admitted { slot: u32, prompt: u32, cached: u32 },
    PrefillChunk { slot: u32 },
    Token { slot: u32, bytes: Vec<u8> },
    Done { slot: u32, length: bool },
    Error { slot: u32, message: String },
}

fn check_slot(slot: u32, max_batch: u32) -> Result<(), BatchError> {
    if slot >= max_batch {
        return Err(BatchError::InvalidSlot { slot, max_batch });
    }
    Ok(())
}

pub async fn write_handshake(
    writer: &mut (impl AsyncWrite + Unpin),
    handshake: Handshake,
) -> io::Result<()> {
    BatchConfig::new(handshake.max_batch as usize)?;
    writer.write_all(Q4B1_MAGIC).await?;
    writer.write_u32_le(handshake.max_batch).await?;
    writer.write_u32_le(handshake.max_seq).await?;
    Ok(())
}

pub async fn read_handshake(reader: &mut (impl AsyncRead + Unpin)) -> io::Result<Handshake> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).await?;
    if &magic != Q4B1_MAGIC {
        return Err(BatchError::InvalidMagic(magic).into());
    }
    let max_batch = reader.read_u32_le().await?;
    BatchConfig::new(max_batch as usize)?;
    let max_seq = reader.read_u32_le().await?;
    Ok(Handshake { max_batch, max_seq })
}

pub async fn write_command(
    writer: &mut (impl AsyncWrite + Unpin),
    cmd: &Command,
    max_batch: u32,
) -> io::Result<()> {
    match cmd {
        Command::Admit {
            slot,
            limit_word,
            input,
        } => {
            check_slot(*slot, max_batch)?;
            if input.len() > MAX_BATCH_INPUT_BYTES {
                return Err(BatchError::PayloadTooLarge(input.len()).into());
            }
            writer.write_u32_le(CMD_ADMIT).await?;
            writer.write_u32_le(*slot).await?;
            writer.write_u32_le(*limit_word).await?;
            writer.write_u32_le(input.len() as u32).await?;
            writer.write_all(input).await?;
        }
        Command::Step { grants } => {
            if grants.len() > max_batch as usize {
                return Err(BatchError::PayloadTooLarge(grants.len()).into());
            }
            writer.write_u32_le(CMD_STEP).await?;
            writer.write_u32_le(grants.len() as u32).await?;
            for grant in grants {
                check_slot(grant.slot, max_batch)?;
                writer.write_u32_le(grant.slot).await?;
                writer.write_u32_le(grant.grant_word).await?;
            }
        }
        Command::Cancel { slot } => {
            check_slot(*slot, max_batch)?;
            writer.write_u32_le(CMD_CANCEL).await?;
            writer.write_u32_le(*slot).await?;
        }
    }
    Ok(())
}

pub async fn read_command(
    reader: &mut (impl AsyncRead + Unpin),
    max_batch: u32,
) -> io::Result<Command> {
    let tag = reader.read_u32_le().await?;
    match tag {
        CMD_ADMIT => {
            let slot = reader.read_u32_le().await?;
            check_slot(slot, max_batch)?;
            let limit_word = reader.read_u32_le().await?;
            let len = reader.read_u32_le().await? as usize;
            if len > MAX_BATCH_INPUT_BYTES {
                return Err(BatchError::PayloadTooLarge(len).into());
            }
            let mut input = vec![0u8; len];
            reader.read_exact(&mut input).await?;
            Ok(Command::Admit {
                slot,
                limit_word,
                input,
            })
        }
        CMD_STEP => {
            let count = reader.read_u32_le().await? as usize;
            if count > max_batch as usize {
                return Err(BatchError::PayloadTooLarge(count).into());
            }
            let mut grants = Vec::with_capacity(count);
            for _ in 0..count {
                let slot = reader.read_u32_le().await?;
                check_slot(slot, max_batch)?;
                let grant_word = reader.read_u32_le().await?;
                grants.push(SlotGrant { slot, grant_word });
            }
            Ok(Command::Step { grants })
        }
        CMD_CANCEL => {
            let slot = reader.read_u32_le().await?;
            check_slot(slot, max_batch)?;
            Ok(Command::Cancel { slot })
        }
        other => Err(BatchError::InvalidFrameTag(other).into()),
    }
}

pub async fn write_reply(
    writer: &mut (impl AsyncWrite + Unpin),
    reply: &Reply,
    max_batch: u32,
    max_seq: u32,
) -> io::Result<()> {
    match reply {
        Reply::Admitted {
            slot,
            prompt,
            cached,
        } => {
            check_slot(*slot, max_batch)?;
            if *prompt > max_seq || (*prompt > 0 && *cached >= *prompt) {
                return Err(BatchError::InvalidPromptCounts {
                    prompt: *prompt,
                    cached: *cached,
                    max_seq,
                }
                .into());
            }
            writer.write_u32_le(REPLY_ADMITTED).await?;
            writer.write_u32_le(*slot).await?;
            writer.write_u32_le(*prompt).await?;
            writer.write_u32_le(*cached).await?;
        }
        Reply::PrefillChunk { slot } => {
            check_slot(*slot, max_batch)?;
            writer.write_u32_le(REPLY_PREFILL_CHUNK).await?;
            writer.write_u32_le(*slot).await?;
        }
        Reply::Token { slot, bytes } => {
            check_slot(*slot, max_batch)?;
            if bytes.len() > MAX_TOKEN_BYTES {
                return Err(BatchError::PayloadTooLarge(bytes.len()).into());
            }
            writer.write_u32_le(REPLY_TOKEN).await?;
            writer.write_u32_le(*slot).await?;
            writer.write_u32_le(bytes.len() as u32).await?;
            writer.write_all(bytes).await?;
        }
        Reply::Done { slot, length } => {
            check_slot(*slot, max_batch)?;
            writer.write_u32_le(REPLY_DONE).await?;
            writer.write_u32_le(*slot).await?;
            writer.write_u32_le(u32::from(*length)).await?;
        }
        Reply::Error { slot, message } => {
            check_slot(*slot, max_batch)?;
            if message.len() > MAX_ERROR_BYTES {
                return Err(BatchError::PayloadTooLarge(message.len()).into());
            }
            writer.write_u32_le(REPLY_ERROR).await?;
            writer.write_u32_le(*slot).await?;
            writer.write_u32_le(message.len() as u32).await?;
            writer.write_all(message.as_bytes()).await?;
        }
    }
    Ok(())
}

pub async fn read_reply(
    reader: &mut (impl AsyncRead + Unpin),
    max_batch: u32,
    max_seq: u32,
) -> io::Result<Reply> {
    let tag = reader.read_u32_le().await?;
    match tag {
        REPLY_ADMITTED => {
            let slot = reader.read_u32_le().await?;
            check_slot(slot, max_batch)?;
            let prompt = reader.read_u32_le().await?;
            let cached = reader.read_u32_le().await?;
            if prompt > max_seq || (prompt > 0 && cached >= prompt) {
                return Err(BatchError::InvalidPromptCounts {
                    prompt,
                    cached,
                    max_seq,
                }
                .into());
            }
            Ok(Reply::Admitted {
                slot,
                prompt,
                cached,
            })
        }
        REPLY_PREFILL_CHUNK => {
            let slot = reader.read_u32_le().await?;
            check_slot(slot, max_batch)?;
            Ok(Reply::PrefillChunk { slot })
        }
        REPLY_TOKEN => {
            let slot = reader.read_u32_le().await?;
            check_slot(slot, max_batch)?;
            let len = reader.read_u32_le().await? as usize;
            if len > MAX_TOKEN_BYTES {
                return Err(BatchError::PayloadTooLarge(len).into());
            }
            let mut bytes = vec![0u8; len];
            reader.read_exact(&mut bytes).await?;
            Ok(Reply::Token { slot, bytes })
        }
        REPLY_DONE => {
            let slot = reader.read_u32_le().await?;
            check_slot(slot, max_batch)?;
            let length = reader.read_u32_le().await? != 0;
            Ok(Reply::Done { slot, length })
        }
        REPLY_ERROR => {
            let slot = reader.read_u32_le().await?;
            check_slot(slot, max_batch)?;
            let len = reader.read_u32_le().await? as usize;
            if len > MAX_ERROR_BYTES {
                return Err(BatchError::PayloadTooLarge(len).into());
            }
            let mut raw = vec![0u8; len];
            reader.read_exact(&mut raw).await?;
            let message = String::from_utf8(raw).map_err(|_| BatchError::InvalidUtf8)?;
            Ok(Reply::Error { slot, message })
        }
        other => Err(BatchError::InvalidFrameTag(other).into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_config_rejects_zero_and_oversized_values() {
        assert_eq!(BatchConfig::new(0), Err(BatchError::InvalidMaxBatch(0)));
        assert_eq!(
            BatchConfig::new(MAX_CONFIGURED_BATCH + 1),
            Err(BatchError::InvalidMaxBatch(
                (MAX_CONFIGURED_BATCH + 1) as u32
            ))
        );
        assert_eq!(BatchConfig::new(4).unwrap().max_batch, 4);
    }

    #[test]
    fn slot_allocator_reuses_released_slots_and_rejects_invalid_ops() {
        let mut pool = SlotAllocator::new(2).unwrap();
        assert_eq!(pool.acquire(), Some(0));
        assert_eq!(pool.acquire(), Some(1));
        assert_eq!(pool.acquire(), None);
        assert_eq!(pool.active_count(), 2);
        assert_eq!(
            pool.mark_occupied(0),
            Err(BatchError::SlotOccupied(0))
        );
        assert_eq!(
            pool.release(2),
            Err(BatchError::InvalidSlot {
                slot: 2,
                max_batch: 2
            })
        );
        pool.release(0).unwrap();
        assert_eq!(pool.release(0), Err(BatchError::SlotEmpty(0)));
        assert_eq!(pool.acquire(), Some(0));
    }

    #[tokio::test]
    async fn q4b1_handshake_command_and_reply_round_trip() {
        let mut wire = Vec::new();
        let hs = Handshake {
            max_batch: 4,
            max_seq: 524_288,
        };
        write_handshake(&mut wire, hs).await.unwrap();
        let cmds = [
            Command::Admit {
                slot: 1,
                limit_word: 128,
                input: b"hello".to_vec(),
            },
            Command::Step {
                grants: vec![
                    SlotGrant {
                        slot: 0,
                        grant_word: 1,
                    },
                    SlotGrant {
                        slot: 1,
                        grant_word: 17,
                    },
                ],
            },
            Command::Cancel { slot: 3 },
        ];
        for cmd in &cmds {
            write_command(&mut wire, cmd, 4).await.unwrap();
        }
        let replies = [
            Reply::Admitted {
                slot: 1,
                prompt: 100,
                cached: 64,
            },
            Reply::PrefillChunk { slot: 1 },
            Reply::Token {
                slot: 0,
                bytes: b" world".to_vec(),
            },
            Reply::Done {
                slot: 0,
                length: false,
            },
            Reply::Error {
                slot: 3,
                message: "cancelled".to_owned(),
            },
        ];
        for reply in &replies {
            write_reply(&mut wire, reply, 4, 524_288).await.unwrap();
        }

        let mut cursor = wire.as_slice();
        assert_eq!(read_handshake(&mut cursor).await.unwrap(), hs);
        for expected in &cmds {
            assert_eq!(&read_command(&mut cursor, 4).await.unwrap(), expected);
        }
        for expected in &replies {
            assert_eq!(&read_reply(&mut cursor, 4, 524_288).await.unwrap(), expected);
        }
        assert!(cursor.is_empty());
    }

    #[tokio::test]
    async fn q4b1_rejects_bad_magic_out_of_range_slot_and_invalid_counts() {
        let bad_magic = b"Q4W4\x02\x00\x00\x00\x00\x01\x00\x00";
        let err = read_handshake(&mut bad_magic.as_slice()).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("invalid Q4B1 magic"));

        let mut buf = Vec::new();
        let err = write_command(&mut buf, &Command::Cancel { slot: 4 }, 4)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("out of range"));

        let err = write_reply(
            &mut buf,
            &Reply::Admitted {
                slot: 0,
                prompt: 64,
                cached: 64,
            },
            4,
            524_288,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("invalid prompt counts"));
    }
}
