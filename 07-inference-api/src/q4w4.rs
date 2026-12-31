//! Q4W4 grant contract between the API worker session and the engine.
//!
//! A request has two phases. While the prompt is still being read, the API may
//! send a normal grant or cancel. After the engine reports ready-to-write, the
//! API may send a decode grant or a forced wrap-up token. A grant that arrives
//! in the wrong phase is a protocol error for that request. It is not a reason
//! to kill the worker.

/// Prefill chunk finished; more prompt tokens remain.
pub const PREFILL_PROGRESS: u32 = 0xffff_ffff;
/// Disk snapshot follows this word, preceding the prefill progress or ready frame for the same grant.
pub const SNAPSHOT: u32 = 0xffff_fffe;
/// Sampled decode candidate list follows this word.
pub const SAMPLING: u32 = 0xffff_fffd;
/// Selected token ID follows this word.
pub const TRACE: u32 = 0xffff_fffc;
/// Prompt is fully read. Decode grants and forced tokens are now legal.
pub const READY_TO_WRITE: u32 = 0xffff_fffb;
/// Current request is rejected. The worker stays in the request loop.
pub const PROTOCOL_ERROR: u32 = 0xffff_fffa;
/// Free GPU 1 expert-cache memory so the vision encoder can allocate.
pub const VISION_PARK: u32 = 0xffff_fff9;
/// Rebuild GPU 1's expert cache after the vision encoder exits.
pub const VISION_RESTORE: u32 = 0xffff_fff8;
/// Handshake bit: worker can park GPU 1 for a dynamic vision encode.
pub const VISION_PARK_CAPABILITY: u32 = 1 << 26;

/// Phase of one Q4W4 request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Engine is still consuming prompt tokens.
    Reading,
    /// Prompt is fully read. Reply tokens and forced tokens are legal.
    Writing,
}

impl Phase {
    /// A fully reused prompt can start in writing. The engine decode cursor
    /// begins at `prompt - 1`, so reuse of that many tokens skips prefill.
    pub fn after_prompt(prompt: u32, cached: u32) -> Self {
        if prompt > 0 && cached >= prompt.saturating_sub(1) {
            Self::Writing
        } else {
            Self::Reading
        }
    }

    /// Forced wrap-up tokens are decode-only.
    pub fn can_force(self) -> bool {
        matches!(self, Self::Writing)
    }
}

/// API-side session for one Q4W4 request.
///
/// The thinking policy chooses wrap-up tokens. This session decides when those
/// tokens may be sent, using only frames the engine already returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerSession {
    phase: Phase,
}

impl WorkerSession {
    /// Start a session from the accepted prompt length and reused prefix.
    pub fn after_prompt(prompt: u32, cached: u32) -> Self {
        Self {
            phase: Phase::after_prompt(prompt, cached),
        }
    }

    /// Current request phase.
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// True when a forced wrap-up token may be sent.
    pub fn can_force(&self) -> bool {
        self.phase.can_force()
    }

    /// Prefill progress keeps the session in reading.
    pub fn observe_progress(&mut self) {
        self.phase = Phase::Reading;
    }

    /// Ready-to-write or the first reply token moves the session to writing.
    pub fn observe_ready(&mut self) {
        self.phase = Phase::Writing;
    }

    /// A reply token means decode has started, even if an older worker never
    /// sent the ready frame.
    pub fn observe_token(&mut self) {
        self.phase = Phase::Writing;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unread_prompt_starts_in_reading() {
        let session = WorkerSession::after_prompt(16, 0);
        assert_eq!(session.phase(), Phase::Reading);
        assert!(!session.can_force());
    }

    #[test]
    fn fully_reused_prompt_starts_in_writing() {
        let session = WorkerSession::after_prompt(16, 15);
        assert_eq!(session.phase(), Phase::Writing);
        assert!(session.can_force());
    }

    #[test]
    fn progress_keeps_reading_and_ready_opens_writing() {
        let mut session = WorkerSession::after_prompt(16, 0);
        session.observe_progress();
        assert_eq!(session.phase(), Phase::Reading);
        assert!(!session.can_force());
        session.observe_ready();
        assert_eq!(session.phase(), Phase::Writing);
        assert!(session.can_force());
    }

    #[test]
    fn first_reply_token_opens_writing_for_an_older_worker() {
        let mut session = WorkerSession::after_prompt(16, 0);
        session.observe_token();
        assert_eq!(session.phase(), Phase::Writing);
        assert!(session.can_force());
    }
}
