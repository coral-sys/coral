.section .rodata
.globl coral_sum_two_object
.hidden coral_sum_two_object
.balign 4096
coral_sum_two_object:
.incbin "car_1stage_bf16_w2.hsaco"
.globl coral_sum_copy_object
.hidden coral_sum_copy_object
.balign 4096
coral_sum_copy_object:
.incbin "copy16.hsaco"
.section .note.GNU-stack,"",@progbits
