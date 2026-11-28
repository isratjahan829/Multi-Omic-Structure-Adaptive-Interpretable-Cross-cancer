"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { loadBundle, totalBytes } from "@/lib/load";
import { predict, Weights } from "@/lib/mosaic";
import type { Bundle, Prediction } from "@/lib/mosaic";
import { ProbabilityBars, SurvivalCurve } from "./charts";

type Loaded = { bundle: Bundle; weights: Weights };

export default function Page() {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [status, setStatus] = useState("loading the trained model…");
  const [error, setError] = useState<string | null>(null);
  const [which, setWhich] = useState(0);
  const [edits, setEdits] = useState<Record<number, number>>({});
  const [gene, setGene] = useState(0);
  const [pred, setPred] = useState<Prediction | null>(null);
  const [ms, setMs] = useState(0);
  const xRef = useRef<Float32Array | null>(null);

  useEffect(() => {
    let dead = false;
    loadBundle("model", (f) => !dead && setStatus(`loading ${f}…`))
      .then((b) => {
        if (dead) return;
        setLoaded(b);
        setStatus("");
      })
      .catch((e) => !dead && setError(String(e.message ?? e)));
    return () => {
      dead = true;
    };
  }, []);

  const m = loaded?.bundle.manifest;
  const G = m?.dims.genes ?? 0;
  const F = m?.dims.node_features ?? 0;
  const C = m?.dims.clinical ?? 0;

  /** The patient's own feature vector, with whatever the sliders changed. */
  const features = useMemo(() => {
    if (!loaded || !m) return null;
    const x = new Float32Array(
      loaded.bundle.examplesX.subarray(which * G * F, (which + 1) * G * F),
    );
    for (const [k, v] of Object.entries(edits)) x[Number(k)] = v;
    xRef.current = x;
    return x;
  }, [loaded, m, which, edits, G, F]);

  useEffect(() => {
    if (!loaded || !features || !m) return;
    const clin = loaded.bundle.examplesClinical.subarray(
      which * C, (which + 1) * C,
    );
    const t0 = performance.now();
    const p = predict(features, clin as Float32Array, loaded.bundle,
                      loaded.weights);
    setMs(performance.now() - t0);
    setPred(p);
  }, [loaded, features, which, C, m]);

  const reset = useCallback(() => setEdits({}), []);

  if (error) {
    return (
      <main className="wrap">
        <h1>MOSAIC-GNN live demo</h1>
        <div className="banner">
          <strong>The model could not be loaded.</strong> {error}
          <br />
          The exported weights live in <code>public/model</code>. Build them
          with <code>python scripts/export_webapp_model.py</code> from the
          repository root.
        </div>
      </main>
    );
  }

  if (!loaded || !m || !pred) {
    return (
      <main className="wrap">
        <h1>MOSAIC-GNN live demo</h1>
        <p className="spinner">{status || "running the first prediction…"}</p>
      </main>
    );
  }

  const ex = m.examples[which];
  const classes = m.names.classes;
  const trueIdx = classes.indexOf(ex.cohort);
  const order = Array.from(pred.prob.keys()).sort(
    (a, b) => pred.prob[b] - pred.prob[a],
  );
  const top = order.slice(0, 8);
  const edited = Object.keys(edits).length > 0;

  // The genes the model leaned on most for this patient, which are the ones
  // worth offering to change.
  const geneOrder = Array.from(pred.geneGate.keys()).sort(
    (a, b) => pred.geneGate[b] - pred.geneGate[a],
  );
  const offer = geneOrder.slice(0, 24);
  const gIdx = offer[Math.min(gene, offer.length - 1)];

  const mutChannel = m.names.blocks.indexOf("mut");
  const expChannel = m.names.blocks.indexOf("exp");
  const cnaChannel = m.names.blocks.indexOf("cna");

  const valueAt = (g: number, ch: number) =>
    features![g * F + ch];

  const setValue = (g: number, ch: number, v: number) =>
    setEdits((e) => ({ ...e, [g * F + ch]: v }));

  // For the mutation channel the two values a gene actually takes across the
  // example patients are the only meaningful settings, so the toggle snaps
  // between them rather than inventing a scale.
  const mutRange = (g: number): [number, number] | null => {
    if (mutChannel < 0) return null;
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < m.examples.length; i++) {
      const v = loaded.bundle.examplesX[i * G * F + g * F + mutChannel];
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    return hi - lo < 1e-6 ? null : [lo, hi];
  };
  const mr = mutRange(gIdx);
  const mutNow = mutChannel >= 0 ? valueAt(gIdx, mutChannel) : 0;
  const mutOn = mr ? Math.abs(mutNow - mr[1]) < Math.abs(mutNow - mr[0]) : false;

  const fid = m.fidelity as {
    batch_of_one_vs_batch_of_64?: Record<string, number>;
    deterministic_vs_published?: Record<string, Record<string, number>>;
  };
  const be = fid.batch_of_one_vs_batch_of_64;

  return (
    <main className="wrap">
      <h1>MOSAIC-GNN, running live</h1>
      <p className="sub">
        The trained pan-cancer model from the project report, executing in
        your browser on real held-out TCGA patients. {m.dims.anchors.toLocaleString()} training
        patients travel with it as graph anchors; nothing is sent to a server.
      </p>

      <div className="banner">
        <strong>A research demonstration, not a clinical tool.</strong> These
        are retrospective predictions from a model that has never been
        validated prospectively, on patients whose data is public and
        de-identified. Nothing here should inform the care of any person.
      </div>

      <div className="grid">
        <div>
          <div className="card">
            <h2>Patient</h2>
            <label htmlFor="patient">
              One of {m.examples.length} held-out patients, none of which the
              model was trained on
            </label>
            <select
              id="patient"
              value={which}
              onChange={(e) => {
                setWhich(Number(e.target.value));
                setEdits({});
              }}
            >
              {m.examples.map((p, i) => (
                <option key={p.patient} value={i}>
                  {p.cohort} · patient {p.patient} ·{" "}
                  {p.time_months === null
                    ? "no follow-up recorded"
                    : `${p.event ? "died" : "censored"} at ` +
                      `${p.time_months.toFixed(0)} mo`}
                </option>
              ))}
            </select>
            <div className="kv" style={{ marginTop: 12 }}>
              <span>True tissue of origin</span>
              <span className="mono">{ex.cohort}</span>
            </div>
            <div className="kv">
              <span>Follow-up</span>
              <span className="mono">
                {ex.time_months === null
                  ? "not recorded"
                  : `${ex.time_months.toFixed(1)} months, ` +
                    `${ex.event ? "death observed" : "censored"}`}
              </span>
            </div>
            <div className="kv">
              <span>Forward pass</span>
              <span className="mono">{ms.toFixed(0)} ms</span>
            </div>
          </div>

          <div className="card">
            <h2>Change an input</h2>
            <p style={{ fontSize: 13.5 }}>
              The {offer.length} genes this patient&apos;s own attention
              weighted most. Values are the model&apos;s standardised inputs,
              so a step of 1 is one standard deviation of that gene across the
              training fold.
            </p>
            <label htmlFor="gene">Gene</label>
            <select
              id="gene"
              value={Math.min(gene, offer.length - 1)}
              onChange={(e) => setGene(Number(e.target.value))}
            >
              {offer.map((g, i) => (
                <option key={g} value={i}>
                  {m.names.genes[g]}
                </option>
              ))}
            </select>

            {mr && (
              <div className="row" style={{ marginTop: 14 }}>
                <span style={{ fontSize: 13.5 }}>
                  Mutation in {m.names.genes[gIdx]}
                </span>
                <button
                  className="ghost"
                  onClick={() =>
                    setValue(gIdx, mutChannel, mutOn ? mr[0] : mr[1])
                  }
                >
                  {mutOn ? "present → remove" : "absent → add"}
                </button>
              </div>
            )}

            {expChannel >= 0 && (
              <>
                <label htmlFor="exp">
                  Expression of {m.names.genes[gIdx]}:{" "}
                  <span className="mono">
                    {valueAt(gIdx, expChannel).toFixed(2)}
                  </span>
                </label>
                <input
                  id="exp"
                  type="range"
                  min={-4}
                  max={4}
                  step={0.1}
                  value={valueAt(gIdx, expChannel)}
                  onChange={(e) =>
                    setValue(gIdx, expChannel, Number(e.target.value))
                  }
                />
              </>
            )}
            {cnaChannel >= 0 && (
              <>
                <label htmlFor="cna">
                  Copy number of {m.names.genes[gIdx]}:{" "}
                  <span className="mono">
                    {valueAt(gIdx, cnaChannel).toFixed(2)}
                  </span>
                </label>
                <input
                  id="cna"
                  type="range"
                  min={-4}
                  max={4}
                  step={0.1}
                  value={valueAt(gIdx, cnaChannel)}
                  onChange={(e) =>
                    setValue(gIdx, cnaChannel, Number(e.target.value))
                  }
                />
              </>
            )}
            <div className="row" style={{ marginTop: 14 }}>
              <span className="pill">
                {edited
                  ? `${Object.keys(edits).length} value(s) changed`
                  : "unchanged patient"}
              </span>
              <button className="ghost" onClick={reset} disabled={!edited}>
                Reset
              </button>
            </div>
          </div>
        </div>

        <div>
          <div className="card">
            <h2>Predicted tissue of origin</h2>
            <ProbabilityBars
              labels={top.map((i) => classes[i])}
              values={top.map((i) => pred.prob[i])}
              highlight={top.map((i) => i === trueIdx)}
            />
            <div className="hint">
              Green is the patient&apos;s true tissue. The model chooses
              between all {classes.length} cohorts; the eight most likely are
              shown.
            </div>
          </div>

          <div className="card">
            <h2>Survival</h2>
            <SurvivalCurve
              survival={Array.from(pred.survival)}
              observed={ex.time_months}
              event={ex.event === 1}
            />
            <div className="kv" style={{ marginTop: 10 }}>
              <span>Risk score (higher is worse)</span>
              <span className="mono">{pred.risk.toFixed(4)}</span>
            </div>
            <div className="hint">
              The curve is the model&apos;s discrete-time hazard head, turned
              into a survival probability over its twelve intervals. The
              marker is this patient&apos;s observed follow-up.
            </div>
          </div>

          <div className="card">
            <h2>Who the patient graph attached to</h2>
            <p style={{ fontSize: 13.5 }}>
              The model builds a graph over patients as part of its forward
              pass. These are the{" "}
              {pred.neighbours.length} training patients it linked this one to,
              and the weight each one carried.
            </p>
            <table>
              <thead>
                <tr>
                  <th>Training anchor</th>
                  <th className="num">Similarity</th>
                  <th className="num">Weight</th>
                </tr>
              </thead>
              <tbody>
                {pred.neighbours.map((n) => (
                  <tr key={n.index}>
                    <td className="mono">#{n.index}</td>
                    <td className="num mono">{n.similarity.toFixed(3)}</td>
                    <td className="num mono">{n.weight.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="card" style={{ marginTop: 6 }}>
        <h2>What this page computes, and how it differs from the report</h2>
        <p>
          Every number above comes from the trained weights, run here. The
          browser implementation is checked against the PyTorch model on these
          same {m.examples.length} patients before release, and two honest
          differences from the published evaluation remain.
        </p>
        <h3>The published predictions average 30 MC-dropout passes</h3>
        <p>
          This page runs the deterministic forward, with dropout off, which is
          what one prediction should be. Across the held-out fold the two
          agree closely: balanced accuracy{" "}
          <span className="mono">
            {fid.deterministic_vs_published?.balanced_accuracy?.published_mc?.toFixed(4)}
          </span>{" "}
          published against{" "}
          <span className="mono">
            {fid.deterministic_vs_published?.balanced_accuracy?.deterministic?.toFixed(4)}
          </span>{" "}
          deterministic, and C-index{" "}
          <span className="mono">
            {fid.deterministic_vs_published?.c_index?.published_mc?.toFixed(4)}
          </span>{" "}
          against{" "}
          <span className="mono">
            {fid.deterministic_vs_published?.c_index?.deterministic?.toFixed(4)}
          </span>
          .
        </p>
        <h3>A prediction depends on who else is in the batch</h3>
        <p>
          The published evaluation ran in batches of 64 and let those patients
          act as graph anchors for each other. This page predicts one patient
          at a time against the training anchors only. Measured over{" "}
          {be?.patients} held-out patients, that changes a class probability by
          up to{" "}
          <span className="mono">{be?.max_abs_prob_diff?.toExponential(2)}</span>{" "}
          (median{" "}
          <span className="mono">
            {be?.median_abs_prob_diff?.toExponential(2)}
          </span>
          ), the risk score by up to{" "}
          <span className="mono">{be?.max_abs_risk_diff?.toExponential(2)}</span>
          , and the single most likely tissue for{" "}
          <span className="mono">
            {be?.top1_class_changes} of {be?.patients}
          </span>{" "}
          of them. That is a property of the architecture, not of this page,
          and it is worth knowing before any prediction here is quoted.
        </p>
      </div>

      <footer>
        {(totalBytes(loaded.bundle) / 1e6).toFixed(1)} MB of weights and
        anchors, {m.dims.genes} genes, {m.dims.edges.toLocaleString()} gene-graph
        edges, {m.dims.anchors.toLocaleString()} anchors. Data from The Cancer
        Genome Atlas via cBioPortal; the model, the report and the code are in
        the project repository.
      </footer>
    </main>
  );
}
