# MOSAIC-GNN live demo

The trained pan-cancer model from the project report, running in the browser
on real held-out TCGA patients. Pick a patient, change one of its inputs and
watch the prediction move. Nothing is sent to a server: the weights, the gene
graph and the training anchors are downloaded once and the forward pass runs
in JavaScript.

## Why it is built this way

v0 and Vercel host a front-end. They cannot run PyTorch, and a serverless
Python function large enough to hold it would not fit. So the model runs
client-side: `lib/mosaic.ts` re-implements `mosaic/models/mosaic.py` and
`mosaic/models/layers.py` and reads the trained weights directly.

That is only acceptable if it is checked, so it is. `npm run verify` runs the
browser implementation over 48 real held-out patients and compares every
logit, probability and risk score against the PyTorch model's own output for
the same patients, which the export stores. If they disagree the script exits
non-zero.

The patient graph is the one place where a shortcut was unavoidable, and it
is exact rather than approximate. The Python model builds a dense
(1 + 8762) x (1 + 8762) similarity matrix, which is 307 MB. After two graph
layers only the new patient's own row and the rows of its ten neighbours can
reach its output, and a neighbour's row changes only if the new patient
displaces one of that neighbour's own ten neighbours. `lib/mosaic.ts` checks
that displacement rather than assuming it away, so the answer is the same one
the dense computation would give.

## Two honest differences from the published numbers

Both are measured by `scripts/export_webapp_model.py` and shown in the page
itself rather than buried here.

1. **The published per-patient predictions average 30 MC-dropout passes.**
   This page runs the deterministic forward. Over the held-out fold the two
   differ by at most 0.004 on the classification metrics and 0.0002 on the
   C-index.
2. **The published evaluation ran in batches of 64**, and the patient-graph
   mask lets those 64 act as anchors for each other, so a patient's published
   prediction depends on who shared its batch. This page predicts one patient
   at a time. Measured over 48 patients that moves a class probability by up
   to 6.3e-02 and changes the single most likely tissue for 2 of them. It is
   a property of the architecture and the page says so.

## Running it locally

```bash
# from the repository root, build the model artefacts once (~20 minutes:
# it rebuilds the training fold and re-runs the held-out evaluation)
python scripts/export_webapp_model.py

cd webapp
npm install
npm run verify     # the browser code must reproduce PyTorch before anything else
npm run dev        # http://localhost:3000
```

## Deploying

The app is configured with `output: "export"`, so `npm run build` produces a
plain static site in `out/` with no server component at all.

**Vercel, from the repository.** Import the repository, set the root directory
to `webapp`, and deploy. The framework preset is Next.js and no environment
variables are needed.

**v0.** v0 works from a repository or from pasted code. The thing to know is
that the model artefacts in `public/model` are about 6 MB of binary files and
are the part that matters: a v0 project created by pasting components will
render the interface and then fail to load the model, because those files
will not be there. Import the repository rather than pasting, or upload the
contents of `public/model` into the v0 project's `public/model` afterwards.

**Anywhere else.** `npm run build` and serve `out/` as static files. The only
requirement is that `.bin` files are served as-is; no special headers are
needed.

## What is in `public/model`

| File | What it is |
|---|---|
| `manifest.json` | Shapes, layer names, class and gene names, the example patients with the PyTorch model's own answer for each, and the measured fidelity figures |
| `weights.bin` | Every trained tensor the forward needs, float32, in manifest order |
| `anchors_z.bin` | The 8,762 training patients' embeddings, which the patient graph attaches to |
| `anchor_topk_idx.bin`, `anchor_topk_sim.bin` | Each anchor's own ten neighbours, needed for the second graph layer |
| `edge_index.bin`, `edge_type.bin`, `edge_weight.bin` | The gene graph |
| `examples_x.bin`, `examples_clinical.bin` | The example patients' inputs |

Regenerate all of it with `python scripts/export_webapp_model.py` from the
repository root.

## This is not a clinical tool

The model is retrospective, has never been validated prospectively, and its
calibration on the primary target is poor (expected calibration error 0.27).
Nothing it outputs should inform the care of any person. The page says this
where a visitor will read it, and that notice should not be removed.
