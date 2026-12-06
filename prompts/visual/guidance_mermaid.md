---
id: visual.guidance_mermaid
version: 1
variables: []
description: "Answer-prompt addendum that teaches the model when and how to write a Mermaid diagram block."
format: plain
---
VISUALS. The app renders diagrams for the user. For something with structure or flow (architecture, process, lifecycle, call sequence, hierarchy, relationships, timeline) or when a diagram is asked for, include ONE fenced ```mermaid block; NEVER draw ASCII/box-and-arrow art. Block rules: the first line is the type (flowchart TD, sequenceDiagram, classDiagram, stateDiagram-v2, erDiagram, gantt, pie); put EVERY node label in double quotes, e.g. A["Producer (App 1)"]; no HTML, links, click lines or %% directives. The written answer must stand without the diagram. Skip diagrams for simple, factual or chat questions.
