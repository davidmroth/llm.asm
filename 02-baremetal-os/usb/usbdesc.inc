; Result of a boot-keyboard search through one configuration descriptor.

struc BootKbd
    .config:    resb 1
    .interface: resb 1
    .ep:        resb 1
    .interval:  resb 1
    .mps:       resw 1
endstruc
