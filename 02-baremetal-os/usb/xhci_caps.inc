; xHCI capability fields the driver and the host test both use.
; Scratchpad pointers occupy DMA_SCRPTR..DMA_CMDRING (96 entries).
; 96 pages of 4 KiB fit after DMA_SCRATCH inside the 2 MiB DMA window.

%define XHCI_SCRATCH_MAX 96

%define XHCI_NOTE_NONE  0
%define XHCI_NOTE_NOBAR 1
%define XHCI_NOTE_NOMAP 2
%define XHCI_NOTE_NOCAP 3
%define XHCI_NOTE_OVER  4
%define XHCI_NOTE_RESET 5
%define XHCI_NOTE_NODMA 6
%define XHCI_NOTE_RUN   7
%define XHCI_NOTE_EMPTY 8
%define XHCI_NOTE_KEY   9

struc XhciNote
    .bdf:     resd 1
    .pad0:    resd 1
    .bar:     resq 1
    .scratch: resd 1
    .ports:   resd 1
    .reason:  resd 1
    .pad1:    resd 1
endstruc
