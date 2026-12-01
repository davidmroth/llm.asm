; Input device contract.
;
; The console asks the input bus for the next byte. It never touches a port.
; A new keyboard is a new InputDevice plus one pointer in the bus table.
;
; probe and poll both receive the InputDevice in rdi.
; probe returns eax = 1 when the device can deliver bytes.
; poll returns eax = a byte, or eax = -1 when nothing is waiting.
; rdi (the device) is preserved by keymap helpers.

struc InputDevice
    .ops:   resq 1
    .name:  resq 1
    .alive: resb 1
    .flags: resb 1
    .pad:   resb 6
    .priv:  resq 1
    .note:  resq 1
endstruc

struc InputOps
    .probe: resq 1
    .poll:  resq 1
endstruc

%define INPUT_F_KEYBOARD 1
%define INPUT_NOTES_MAX 768

struc Keymap
    .shift:    resb 1
    .ctrl:     resb 1
    .e0:       resb 1
    .skip:     resb 1
    .hid_mods: resb 1
    .hid_keys: resb 6
    .q:        resb 8
    .head:     resb 1
    .tail:     resb 1
endstruc
