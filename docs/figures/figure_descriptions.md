Figure descriptions and generation specs

Purpose: concise, copy-pasteable instructions for generating final paper figures (ChatGPT/Gemini/Image tools).

Figure 1 — architecture (already provided as SVG)
- filename: figures/architecture.svg
- caption: "Figure 1: Architecture — RoBERTa encoder + dependency graph branch fused for intent classification, with OOS detection and ACTION–OBJECT discovery."
- format: SVG (vector). export also to PNG 1200x420 for PDF.
- notes: simple boxes + arrows, neutral blue/gray palette. Keep labels short, center-aligned.

Figure 2 — main results visualization (table + bar chart)
- filename: figures/main_results.png
- caption: "Table 1 / Figure 2: Main results (Accuracy and Macro-F1) — locked values for Redwood and CLINC150."
- format: PNG (1200x500) or PDF vector if using matplotlib/plotly export.
- render: left: small 4-row tabular snapshot (exact locked numbers); right: grouped bar chart (two groups per dataset: Transformer, Syntax-aware) showing Accuracy (solid) and Macro-F1 (pattern/secondary color). Colors: baseline teal (#2b8cbe), syntax coral (#f28e2b).
- alt text: "Grouped bars comparing accuracy and macro-F1 for Redwood and CLINC150 between transformer and syntax-aware models."

Figure 3 — complexity bucket delta (bar chart)
- filename: figures/complexity_buckets.png
- caption: "Figure 3: CLINC150 complexity buckets — accuracy delta (syntax-aware minus baseline)."
- format: PNG 1000x500 (vector preferable).
- render: horizontal bar chart of Delta Acc for buckets: long, dependency-heavy, short, medium, etc. Highlight positive bars in syntax color; annotate numeric delta on bars. Include counts as secondary labels.
- alt text: "Bar chart of accuracy deltas per complexity bucket showing largest gains in long and dependency-heavy buckets."

Figure 4 — OOS metrics (ROC + PR curves)
- filename: figures/oos_curves.png
- caption: "Figure 4: OOS boundary quality — ROC and Precision-Recall for baseline vs syntax-aware (Redwood and CLINC150)."
- format: PNG 1200x800 (two rows × two columns layout): top row ROC curves (Redwood left, CLINC right); bottom row PR curves (Redwood left, CLINC right). Include AUROC/AUPR annotated in legends.
- render: two lines per plot (baseline, syntax-aware) with matching colors. Use transparent fill for PR area.
- alt text: "ROC and PR curves comparing OOS detection quality for baseline and syntax-aware models on Redwood and CLINC150."

Figure 5 — OOS discovery example clusters
- filename: figures/oos_clusters.png
- caption: "Figure 5: Example OOS discovery clusters labeled with dependency-aware ACTION–OBJECT phrases and representative utterances."
- format: PNG 1200x600 or SVG.
- render: grid of 6 cluster tiles: each tile shows cluster label (short AO phrase), 4 representative utterances (small font), and cluster size. Optionally include a small silhouette of TF-IDF / centroid dot.
- alt text: "Six example clusters from the OOS discovery pipeline with ACTION–OBJECT labels and example utterances."

Figure 6 — qualitative examples (syntax helps)
- filename: figures/qual_examples.png
- caption: "Figure 6: Qualitative examples where dependency-aware fusion corrects intent assignment (pairs)."
- format: PNG 1000x600.
- render: two or three example rows. Each row: left column utterance, middle column baseline prediction (label + wrong parse snippet), right column syntax-aware prediction (label + dependency parse short visualization or arrowed role labels). Use green/red badges for correct/incorrect.
- alt text: "Example utterances with baseline vs syntax-aware predictions and short dependency-role annotations highlighting the improvement."

General production notes
- Prefer vector (SVG/PDF) for diagrams (architecture, clusters) and high-res PNG for charts if submission system dislikes SVG.
- Use consistent fonts (Arial or Noto Sans), sizes: title 16–18pt, labels 10–12pt, axis ticks 9–10pt.
- Color palette: baseline teal (#2b8cbe), syntax coral (#f28e2b), neutral gray for axes and boxes (#4a4a4a). Use color-blind friendly palettes if possible.
- File naming should exactly match the filenames above and be placed in `docs/figures/`.

If you want, I can (A) produce PNG exports of the SVG and simple charts here, or (B) generate matplotlib code snippets you can run locally to produce the charts with locked numbers.
