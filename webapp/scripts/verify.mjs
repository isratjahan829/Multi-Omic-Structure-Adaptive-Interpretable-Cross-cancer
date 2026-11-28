/**
 * Check the browser implementation against the PyTorch model.
 *
 *   npm run verify
 *
 * The export carries, for every example patient, the output of the real
 * PyTorch model for that patient: its logits, its class probabilities, its
 * risk score and its hazards. This script runs lib/mosaic.ts over the same
 * inputs and compares. If the two disagree by more than the tolerance the
 * script exits non-zero and the app must not be shipped, because then the
 * page would be showing something other than the model in the report.
 *
 * The tolerance is not zero and should not be. The Python model aggregates
 * messages with a parallel scatter-add whose summation order is not fixed,
 * and float addition is not associative; this file sums sequentially. The
 * same effect is the measured +/-0.01 run-to-run spread reported in the
 * project. A few parts in a million is agreement; a few parts in a thousand
 * is not, and the threshold sits between them.
 */

import { execFileSync } from "node:child_process";
import { readFileSync, rmSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..");
const model = join(root, "public", "model");
const build = join(root, ".verify");

const TOL_PROB = 2e-4;
const TOL_RISK = 2e-3;

function compile() {
  rmSync(build, { recursive: true, force: true });
  execFileSync(
    "npx",
    ["tsc", join(root, "lib", "mosaic.ts"), "--outDir", build,
      "--module", "es2020", "--target", "es2020", "--moduleResolution",
      "bundler", "--strict", "--skipLibCheck"],
    { stdio: "inherit", cwd: root },
  );
}

function f32(name) {
  return new Float32Array(readFileSync(join(model, name)).buffer.slice(0));
}
function i32(name) {
  return new Int32Array(readFileSync(join(model, name)).buffer.slice(0));
}

async function main() {
  if (!existsSync(join(model, "manifest.json"))) {
    console.error(
      "no exported model under public/model. Run\n" +
      "  python scripts/export_webapp_model.py\n" +
      "from the repository root first.",
    );
    process.exit(2);
  }
  compile();
  const mosaic = await import(join(build, "mosaic.js"));
  const manifest = JSON.parse(readFileSync(join(model, "manifest.json"), "utf8"));

  const bundle = {
    manifest,
    weights: f32("weights.bin"),
    anchorsZ: f32("anchors_z.bin"),
    anchorIdx: i32("anchor_topk_idx.bin"),
    anchorSim: f32("anchor_topk_sim.bin"),
    edgeIndex: i32("edge_index.bin"),
    edgeType: i32("edge_type.bin"),
    edgeWeight: f32("edge_weight.bin"),
    examplesX: f32("examples_x.bin"),
    examplesClinical: f32("examples_clinical.bin"),
  };
  const w = new mosaic.Weights(bundle.weights, manifest.tensors);
  mosaic.setGraph(bundle.edgeIndex, bundle.edgeType, bundle.edgeWeight);
  mosaic.resetCaches();

  const G = manifest.dims.genes;
  const F = manifest.dims.node_features;
  const C = manifest.dims.clinical;
  const xStride = G * F;

  let worstProb = 0;
  let worstRisk = 0;
  let worstLogit = 0;
  let classMismatch = 0;
  const t0 = Date.now();

  manifest.examples.forEach((ex, i) => {
    const x = bundle.examplesX.subarray(i * xStride, (i + 1) * xStride);
    const clin = bundle.examplesClinical.subarray(i * C, (i + 1) * C);
    const got = mosaic.predict(x, clin, bundle, w);
    const wantProb = ex.expected.prob;
    const wantRisk = Array.isArray(ex.expected.risk)
      ? ex.expected.risk[0] : ex.expected.risk;
    let dp = 0;
    let dl = 0;
    for (let k = 0; k < wantProb.length; k++) {
      dp = Math.max(dp, Math.abs(got.prob[k] - wantProb[k]));
      dl = Math.max(dl, Math.abs(got.logits[k] - ex.expected.logits[k]));
    }
    const dr = Math.abs(got.risk - wantRisk);
    worstProb = Math.max(worstProb, dp);
    worstRisk = Math.max(worstRisk, dr);
    worstLogit = Math.max(worstLogit, dl);
    let bestGot = 0;
    let bestWant = 0;
    for (let k = 1; k < wantProb.length; k++) {
      if (got.prob[k] > got.prob[bestGot]) bestGot = k;
      if (wantProb[k] > wantProb[bestWant]) bestWant = k;
    }
    if (bestGot !== bestWant) {
      classMismatch++;
      console.log(
        `  patient ${ex.patient} (${ex.cohort}): class differs, ` +
        `browser says ${manifest.names.classes[bestGot]}, ` +
        `PyTorch says ${manifest.names.classes[bestWant]}`,
      );
    }
  });

  const ms = Date.now() - t0;
  const n = manifest.examples.length;
  console.log(`\n${n} patients checked in ${ms} ms (${(ms / n).toFixed(0)} ms each)`);
  console.log(`  largest logit difference        ${worstLogit.toExponential(2)}`);
  console.log(`  largest probability difference  ${worstProb.toExponential(2)}`);
  console.log(`  largest risk difference         ${worstRisk.toExponential(2)}`);
  console.log(`  predicted class differs for     ${classMismatch} of ${n}`);

  const ok = worstProb <= TOL_PROB && worstRisk <= TOL_RISK && !classMismatch;
  console.log(
    ok
      ? "\nthe browser implementation reproduces the PyTorch model"
      : `\nFAILED: tolerance is ${TOL_PROB} on probabilities and ` +
        `${TOL_RISK} on risk`,
  );
  process.exit(ok ? 0 : 1);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
