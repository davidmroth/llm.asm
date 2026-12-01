; xHCI capability fields shared by usb/xhci_caps.asm, usb/xhci.asm, and
; host unit tests in input/keymap_test.asm.
; Scratchpad pointers sit in an 8 KiB table (1024 entries), covering the full
; 10-bit HCSPARAMS2 architectural range (0..1023 pages) inside the 6 MiB DMA window.

%define XHCI_SCRATCH_MAX 1023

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
    .devs:    resd 1
    .kbds:    resd 1
    .reason:  resd 1
    .pad1:    resd 1
endstruc
