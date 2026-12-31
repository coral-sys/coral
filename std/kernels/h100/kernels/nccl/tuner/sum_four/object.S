.section .rodata
.globl coral_sum_own_object
.hidden coral_sum_own_object
.balign 64
coral_sum_own_object:
.incbin "sum_own.cubin"
.globl coral_sum_large_object
.hidden coral_sum_large_object
.balign 64
coral_sum_large_object:
.incbin "sum_large.cubin"
.section .note.GNU-stack,"",@progbits
