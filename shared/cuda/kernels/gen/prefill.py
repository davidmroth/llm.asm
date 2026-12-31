"""Replacements for prefill kernels."""

import prefill_attention
import prefill_conv
import prefill_flash
import prefill_project
import prefill_scores

FAMILIES = (prefill_scores, prefill_project, prefill_conv, prefill_attention, prefill_flash)


def kernels():
    return [kernel for family in FAMILIES for kernel in family.kernels()]
