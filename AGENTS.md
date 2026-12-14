---
name: intuitive-ui
description: "Generate and review UIs that minimize cognitive load using relative values, visual hierarchy, progressive disclosure, grouping, and recognition over recall. Use when designing dashboards, data displays, forms, or writing prompts for better interfaces."
type: knowledge
lifecycle: active
---

# Intuitive UI — Low Cognitive Load Principles

Apply these rules when generating, reviewing, or prompting for user interfaces so users interpret data and act with less mental effort.

## Core Rules (apply always)

1. Prefer relative/normalized values (percentages, deltas like +12%, ratios) over raw numbers. Show absolute values on demand (hover, expand, tooltip).
2. Use visual encodings: progress bars/gauges for completion, arrows + color for change, sparklines for trends, charts for patterns.
3. Build clear visual hierarchy: primary metric or action is largest, boldest, or highest contrast. One focus per section.
4. Use progressive disclosure: summary and common options first; details, full tables, advanced settings one click away.
5. Group related items with proximity and consistent styling (same color/shape for same type). Labels sit next to their values.
6. Favor recognition over recall: keep current state, filters, and options visible. Use familiar patterns and labeled icons.
7. Stay consistent: same positions, terms, and styles across screens. Follow common conventions.
8. Minimize clutter: every element earns its place. Use whitespace to separate groups. Round numbers sensibly and include units/context.
9. Provide immediate feedback and visible system status.

## Workflow for Generating a UI

1. Identify the primary user goal and key metrics or actions.
2. Choose the highest-level summary view (progress, comparison, trend, or status).
3. Apply relative values and visual encodings to the main data.
4. Establish hierarchy so the primary item stands out immediately.
5. Group related controls and data; hide secondary details behind progressive disclosure.
6. Add consistent labels, feedback states, and familiar patterns.
7. Review against the checklist below before finishing.

## Review Checklist

- [ ] Percentages or deltas used where comparison matters; raw numbers available on demand
- [ ] Visual signals (bars, arrows, color, sparklines) carry meaning
- [ ] One clear primary focus; secondary info visually subordinate
- [ ] Related items grouped; labels adjacent to values
- [ ] Advanced or rare options disclosed progressively
- [ ] Current state and options visible (recognition)
- [ ] Consistent terminology and layout patterns
- [ ] No decorative clutter; high contrast where needed
- [ ] Feedback and status shown immediately

## Prompt Snippet for LLMs

When asking an LLM to generate UI code or descriptions, include:

```
Generate UI that minimizes cognitive load:
- Prefer percentages, deltas (+12%), or normalized values; show absolute on demand.
- Use progress bars, sparklines, color-coded status, and arrows for change.
- Clear hierarchy: primary item largest/highest contrast.
- Progressive disclosure: summary first, details on expand.
- Group related items with proximity and consistent styling.
- Labels next to values; familiar patterns; visible current state.
- Minimal elements; round numbers; include units.
```

## Detailed Principles

See `references/principles.md` for expanded explanations, Gestalt principles, cognitive load background, and data visualization specifics.