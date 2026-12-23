; Public Prefill interface. Callers hand over tokens and a grant.
; Prefill chooses the chunk, pair, and serial schedule and returns how
; many tokens it consumed.

%ifndef PREFILL_INTERFACE
%define PREFILL_INTERFACE 1

extern prefill_max_grant
extern prefill_consume
extern prefill_chunk_limit_for
extern engine_fit_prefill_chunk

%endif
