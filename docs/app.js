const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

if (reducedMotion || !("IntersectionObserver" in window)) {
  document.querySelectorAll(".reveal").forEach((element) => element.classList.add("visible"));
} else {
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      entry.target.classList.add("visible");
      observer.unobserve(entry.target);
    }
  }, { threshold: 0.08 });

  document.querySelectorAll(".reveal").forEach((element) => observer.observe(element));
}

document.querySelectorAll("[data-copy]").forEach((button) => {
  button.addEventListener("click", async () => {
    await navigator.clipboard.writeText(button.dataset.copy);
    const previous = button.textContent;
    button.textContent = "Copied";
    window.setTimeout(() => { button.textContent = previous; }, 1200);
  });
});

const benchmarkData = window.fastNoiseBenchmarks;
const benchmarkGraphs = document.getElementById("benchmark-graphs");
if (benchmarkData && benchmarkGraphs) {
  const shapeSelect = document.getElementById("benchmark-shape");
  const fractalSelect = document.getElementById("benchmark-fractal");
  const tableBody = document.querySelector("#benchmark-table tbody");
  const algorithms = ["OpenSimplex2", "OpenSimplex2S", "Perlin", "Value", "ValueCubic", "Cellular"];
  const accesses = ["Point loop", "Scalar fill", "SIMD fill", "Parallel fill"];
  const names = { ValueCubic: "Value Cubic" };
  const classes = { "Point loop": "point", "Scalar fill": "scalar", "SIMD fill": "simd", "Parallel fill": "parallel" };
  const formatMs = (value) => `${value < 10 ? value.toFixed(3) : value.toFixed(2)} ms`;

  const machine = document.getElementById("benchmark-machine");
  machine.textContent = `Measured ${new Date(benchmarkData.generatedAt).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" })} on ${benchmarkData.cpu}; .NET ${benchmarkData.runtime.replace(/^\.NET\s*/, "")}, ${benchmarkData.logicalProcessors} logical processors. `;

  function renderBenchmarks() {
    benchmarkGraphs.replaceChildren();
    tableBody.replaceChildren();
    const selection = benchmarkData.results.filter((row) => row.shape === shapeSelect.value && row.fractal === fractalSelect.value);

    for (const algorithm of algorithms) {
      const rows = accesses.map((access) => selection.find((row) => row.algorithm === algorithm && row.access === access));
      if (rows.some((row) => !row)) continue;
      const scale = Math.max(...rows.map((row) => row.p90Ms)) * 1.05;

      const card = document.createElement("figure");
      card.className = "benchmark-card";
      const title = document.createElement("figcaption");
      title.textContent = names[algorithm] || algorithm;
      card.append(title);

      const tableRow = document.createElement("tr");
      const heading = document.createElement("td");
      heading.textContent = names[algorithm] || algorithm;
      tableRow.append(heading);

      for (const row of rows) {
        const line = document.createElement("div");
        line.className = "benchmark-row";
        const label = document.createElement("span");
        label.className = "benchmark-row-label";
        label.textContent = row.access;
        const track = document.createElement("span");
        track.className = "benchmark-track";
        track.setAttribute("aria-hidden", "true");
        const bar = document.createElement("span");
        bar.className = `benchmark-bar ${classes[row.access]}`;
        bar.style.width = `${(100 * row.medianMs / scale).toFixed(2)}%`;
        const range = document.createElement("span");
        range.className = "benchmark-range";
        range.style.left = `${(100 * row.p10Ms / scale).toFixed(2)}%`;
        range.style.width = `${(100 * (row.p90Ms - row.p10Ms) / scale).toFixed(2)}%`;
        track.append(bar, range);
        const value = document.createElement("span");
        value.className = "benchmark-value";
        value.textContent = formatMs(row.medianMs);
        value.title = `10th–90th percentile: ${formatMs(row.p10Ms)}–${formatMs(row.p90Ms)}`;
        line.append(label, track, value);
        card.append(line);

        const cell = document.createElement("td");
        cell.textContent = formatMs(row.medianMs);
        cell.title = value.title;
        tableRow.append(cell);
      }

      benchmarkGraphs.append(card);
      tableBody.append(tableRow);
    }
  }

  shapeSelect.addEventListener("change", renderBenchmarks);
  fractalSelect.addEventListener("change", renderBenchmarks);
  renderBenchmarks();
}

const fn2Data = window.fastNoise2Benchmarks;
const fn2Container = document.getElementById("fn2-progression");
if (fn2Data && fn2Container) {
  const scaleSelect = document.getElementById("fn2-scale-select");
  const rows = fn2Data.progression1080p;
  const maxMs = Math.max(...rows.map((r) => r.ms));
  const minLog = Math.log10(0.15);
  const maxLog = Math.log10(maxMs * 1.15);

  function renderFn2Progression() {
    fn2Container.replaceChildren();
    const useLog = !scaleSelect || scaleSelect.value === "log";

    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      const pct = useLog
        ? Math.max(4, Math.min(100, ((Math.log10(r.ms) - minLog) / (maxLog - minLog)) * 100))
        : Math.max(0.8, (r.ms / maxMs) * 100);

      const rowEl = document.createElement("div");
      rowEl.className = "fn2-stage-row";

      const meta = document.createElement("div");
      meta.className = "fn2-stage-meta";
      const strong = document.createElement("strong");
      strong.textContent = r.stage;
      const span = document.createElement("span");
      span.textContent = r.detail;
      meta.append(strong, span);

      const track = document.createElement("div");
      track.className = "fn2-stage-track";
      track.setAttribute("aria-hidden", "true");
      const bar = document.createElement("span");
      bar.className = "fn2-stage-bar" + (i === 0 ? " baseline" : i === rows.length - 1 ? " final" : "");
      bar.style.width = `${pct.toFixed(2)}%`;
      track.append(bar);

      const val = document.createElement("div");
      val.className = "fn2-stage-val";
      val.textContent = `${r.ms < 1 ? r.ms.toFixed(3) : r.ms < 10 ? r.ms.toFixed(2) : r.ms.toFixed(1)} ms`;
      const sub = document.createElement("small");
      sub.textContent = `${r.fps >= 100 ? Math.round(r.fps).toLocaleString() : r.fps.toFixed(1)} FPS · ${r.factor}`;
      val.append(sub);

      rowEl.append(meta, track, val);
      fn2Container.append(rowEl);
    }
  }

  if (scaleSelect) scaleSelect.addEventListener("change", renderFn2Progression);
  renderFn2Progression();
}

const cmpData = fn2Data && fn2Data.v2VsV1;
const cmpCards = document.getElementById("cmp-grid-cards");
if (cmpData && cmpCards) {
  const shapeSel = document.getElementById("cmp-shape");
  const fractalSel = document.getElementById("cmp-fractal");
  const accessSel = document.getElementById("cmp-access");
  const cmpTableBody = document.querySelector("#cmp-grid-table tbody");
  const cmpMachine = document.getElementById("cmp-machine");
  const fmtMs = (v) => v < 0.01 ? `${(v * 1000).toFixed(2)} µs` : v < 1 ? `${v.toFixed(4)} ms` : v < 10 ? `${v.toFixed(3)} ms` : `${v.toFixed(2)} ms`;
  const fmtShort = (v) => v < 1 ? `${v.toFixed(3)} ms` : v < 10 ? `${v.toFixed(2)} ms` : `${v.toFixed(1)} ms`;

  if (cmpMachine && cmpData.generatedAt) {
    const dt = new Date(cmpData.generatedAt).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
    cmpMachine.textContent = `Measured ${dt} on commit ${cmpData.revision} (${cmpData.cpu} + ${cmpData.gpu}, ${cmpData.runtime}, ${cmpData.logicalProcessors} logical processors; 15 interleaved AB/BA CPU pairs, 20 P0-locked single-submit 4-timestamp AB/BA GPU blocks). `;
  }

  function makeBadge(speedup) {
    const badge = document.createElement("span");
    if (speedup >= 1.05) {
      badge.className = "cmp-badge v2-win";
      badge.textContent = `v2 ${speedup >= 10 ? speedup.toFixed(1) : speedup.toFixed(2)}× faster`;
    } else if (speedup <= 0.95) {
      const inv = 1 / Math.max(1e-6, speedup);
      badge.className = "cmp-badge v1-win";
      badge.textContent = `v1 ${inv >= 10 ? inv.toFixed(1) : inv.toFixed(2)}× faster`;
    } else {
      badge.className = "cmp-badge tie";
      badge.textContent = `~tied (${speedup.toFixed(2)}×)`;
    }
    return badge;
  }

  function makeBarRow(labelText, cls, median, p10, p90, scale) {
    const line = document.createElement("div");
    line.className = "benchmark-row cmp-row";
    const label = document.createElement("span");
    label.className = "benchmark-row-label";
    label.textContent = labelText;
    const track = document.createElement("span");
    track.className = "benchmark-track";
    track.setAttribute("aria-hidden", "true");
    const bar = document.createElement("span");
    bar.className = `benchmark-bar ${cls}`;
    bar.style.width = `${Math.max(1.5, (100 * median / scale)).toFixed(2)}%`;
    const range = document.createElement("span");
    range.className = "benchmark-range";
    range.style.left = `${(100 * p10 / scale).toFixed(2)}%`;
    range.style.width = `${Math.max(0.4, (100 * (p90 - p10) / scale)).toFixed(2)}%`;
    track.append(bar, range);
    const val = document.createElement("span");
    val.className = "benchmark-value";
    val.textContent = fmtShort(median);
    val.title = `Median ${fmtMs(median)} (p10–p90: ${fmtMs(p10)}–${fmtMs(p90)})`;
    line.append(label, track, val);
    return line;
  }

  function renderCompareGrid() {
    cmpCards.replaceChildren();
    if (cmpTableBody) cmpTableBody.replaceChildren();
    const rows = cmpData.cpuGridMatrix.filter((r) =>
      r.shape === shapeSel.value && r.fractal === fractalSel.value && r.access === accessSel.value);

    for (const r of rows) {
      const scale = Math.max(r.v1P90Ms, r.v2P90Ms, r.v1MedianMs, r.v2MedianMs) * 1.08;
      const card = document.createElement("figure");
      card.className = "benchmark-card";

      const head = document.createElement("div");
      head.className = "cmp-card-head";
      const title = document.createElement("figcaption");
      title.textContent = r.family;
      head.append(title, makeBadge(r.speedup));
      card.append(head);

      card.append(makeBarRow(`v1 · ${r.v1Label}`, "cmp-v1", r.v1MedianMs, r.v1P10Ms, r.v1P90Ms, scale));
      card.append(makeBarRow(`v2 · ${r.v2Label}`, "cmp-v2", r.v2MedianMs, r.v2P10Ms, r.v2P90Ms, scale));
      cmpCards.append(card);

      if (cmpTableBody) {
        const tr = document.createElement("tr");
        const c0 = document.createElement("td"); c0.textContent = r.family;
        const c1 = document.createElement("td"); c1.textContent = r.v1Label;
        const c2 = document.createElement("td"); c2.textContent = `${fmtMs(r.v1MedianMs)} (${fmtShort(r.v1P10Ms)}–${fmtShort(r.v1P90Ms)})`;
        const c3 = document.createElement("td"); c3.textContent = r.v2Label;
        const c4 = document.createElement("td"); c4.textContent = `${fmtMs(r.v2MedianMs)} (${fmtShort(r.v2P10Ms)}–${fmtShort(r.v2P90Ms)})`;
        const c5 = document.createElement("td"); c5.append(makeBadge(r.speedup));
        tr.append(c0, c1, c2, c3, c4, c5);
        cmpTableBody.append(tr);
      }
    }
  }

  shapeSel.addEventListener("change", renderCompareGrid);
  fractalSel.addEventListener("change", renderCompareGrid);
  accessSel.addEventListener("change", renderCompareGrid);
  renderCompareGrid();

  const pipeContainer = document.getElementById("cmp-pipeline-bars");
  const pipeScale = document.getElementById("cmp-pipeline-scale");
  if (pipeContainer && cmpData.proceduralGraph64 && cmpData.tree64Pipeline) {
    const cpuGraph1T = cmpData.proceduralGraph64.cpu[0];
    const cpuGraph32T = cmpData.proceduralGraph64.cpu[1];
    const gpuGraph = cmpData.proceduralGraph64.gpu;
    const findCpuTree = (id) => cmpData.tree64Pipeline.cpu.find((x) => x.id === id);
    const findGpuTree = (id) => cmpData.tree64Pipeline.gpu.find((x) => x.id === id);

    const v1Oct = findCpuTree("v1_dense_octree");
    const v1T64 = findCpuTree("v1_dense_tree64");
    const v2Ter0 = findCpuTree("v2_ter_lod0");
    const v2Ter2 = findCpuTree("v2_ter_lod2");
    const v2Sky = findCpuTree("v2_vol_sky");
    const gpuLod0 = findGpuTree("gpu_tree64_lod0_v2");
    const gpuScene = findGpuTree("gpu_tree64_scene_v2");
    const gpuLod2 = findGpuTree("gpu_tree64_lod2_v2");
    const gpuSky = findGpuTree("gpu_tree64_sky_v2");

    const baseMs = cpuGraph1T.v1MedianMs;
    const stages = [
      { stage: "v1 ProceduralGraph (1T SIMD)", detail: "Dense 64³ graph evaluation, no 2D column hoisting", ms: cpuGraph1T.v1MedianMs, kind: "v1" },
      { stage: "v2 CompiledGraph2 (1T SIMD)", detail: "Auto-hoisted 2D-in-3D + zero-spill AVX2 IL (4.93× vs v1 1T)", ms: cpuGraph1T.v2MedianMs, kind: "v2" },
      { stage: "v1 Dense → Octree (32T)", detail: `Parallel noise fills + dense ushort[64³] → Octree (${(v1Oct.encodedBytes / 1024).toFixed(1)} KB)`, ms: v1Oct.medianMs, kind: "v1" },
      { stage: "v1 Dense → Tree64 (32T)", detail: `Parallel noise fills + dense ushort[64³] → Tree64 (${(v1T64.encodedBytes / 1024).toFixed(1)} KB)`, ms: v1T64.medianMs, kind: "v1" },
      { stage: "v1 ProceduralGraph (32T)", detail: "32-thread dense graph fill (no sparse tree build)", ms: cpuGraph32T.v1MedianMs, kind: "v1" },
      { stage: "v2 TryCompileTerrain LOD 0", detail: `Zero dense buffer, top-down Tree64 (${(v2Ter0.encodedBytes / 1024).toFixed(1)} KB, 3.3× vs v1 Octree)`, ms: v2Ter0.medianMs, kind: "v2" },
      { stage: "v2 CompiledGraph2 (32T)", detail: "32-thread hoisted AVX2 dense graph (2.38× vs v1 32T)", ms: cpuGraph32T.v2MedianMs, kind: "v2" },
      { stage: "v2 TryCompileTerrain LOD 2", detail: `4³ distant Tree64 on CPU (${(v2Ter2.encodedBytes / 1024).toFixed(1)} KB, 79.5× vs v1 Octree)`, ms: v2Ter2.medianMs, kind: "v2" },
      { stage: "v2 GPU Tree64 LOD 0 (RTX 4090)", detail: `Wave-batched 64× surface chunks (${gpuLod0.chunksPerSecGpu.toLocaleString()} chunks/s · ${gpuLod0.gvoxelsPerSecGpu} GVox/s)`, ms: gpuLod0.perChunkGpuMs, kind: "gpu" },
      { stage: "v2 GPU Graph 64³ (RTX 4090)", detail: `Single-dispatch hoisted 64× chunks (${gpuGraph.chunksPerSecGpu.toLocaleString()} chunks/s · ${gpuGraph.gvoxelsPerSecGpu} GVox/s)`, ms: gpuGraph.perChunkGpuMs, kind: "gpu" },
      { stage: "v2 GPU Tree64 2-Layer Scene", detail: `32 surface + 32 sky chunks (${gpuScene.chunksPerSecGpu.toLocaleString()} chunks/s · ${gpuScene.gvoxelsPerSecGpu} GVox/s)`, ms: gpuScene.perChunkGpuMs, kind: "gpu" },
      { stage: "v2 CPU Sky O(1) Collapse", detail: "Interval root envelope → 16 B Empty Tree64 (1,413× vs v1 Octree)", ms: v2Sky.medianMs, kind: "v2" },
      { stage: "v2 GPU Tree64 LOD 2 / Sky", detail: `LOD 2 ${(gpuLod2.perChunkGpuMs * 1000).toFixed(2)} µs · Sky ${(gpuSky.perChunkGpuMs * 1000).toFixed(2)} µs (${gpuSky.chunksPerSecGpu.toLocaleString()} chunks/s)`, ms: gpuSky.perChunkGpuMs, kind: "gpu" }
    ];

    const maxMs = Math.max(...stages.map((s) => s.ms));
    const minLog = Math.log10(0.0008);
    const maxLog = Math.log10(maxMs * 1.15);

    function renderComparePipeline() {
      pipeContainer.replaceChildren();
      const useLog = !pipeScale || pipeScale.value === "log";

      for (const s of stages) {
        const pct = useLog
          ? Math.max(4, Math.min(100, ((Math.log10(Math.max(0.001, s.ms)) - minLog) / (maxLog - minLog)) * 100))
          : Math.max(0.7, (s.ms / maxMs) * 100);

        const rowEl = document.createElement("div");
        rowEl.className = "fn2-stage-row";

        const meta = document.createElement("div");
        meta.className = "fn2-stage-meta";
        const strong = document.createElement("strong");
        strong.textContent = s.stage;
        const span = document.createElement("span");
        span.textContent = s.detail;
        meta.append(strong, span);

        const track = document.createElement("div");
        track.className = "fn2-stage-track";
        track.setAttribute("aria-hidden", "true");
        const bar = document.createElement("span");
        bar.className = "fn2-stage-bar" + (s.kind === "v1" ? " v1-pipe" : s.kind === "gpu" ? " gpu-pipe" : "");
        bar.style.width = `${pct.toFixed(2)}%`;
        track.append(bar);

        const val = document.createElement("div");
        val.className = "fn2-stage-val";
        val.textContent = s.ms < 0.05 ? `${(s.ms * 1000).toFixed(2)} µs` : `${s.ms < 1 ? s.ms.toFixed(3) : s.ms.toFixed(2)} ms`;
        const factor = baseMs / s.ms;
        const sub = document.createElement("small");
        sub.textContent = factor >= 1000 ? `${Math.round(factor).toLocaleString()}× vs v1 1T` : factor >= 10 ? `${factor.toFixed(0)}× vs v1 1T` : `${factor.toFixed(1)}× vs v1 1T`;
        val.append(sub);

        rowEl.append(meta, track, val);
        pipeContainer.append(rowEl);
      }
    }

    if (pipeScale) pipeScale.addEventListener("change", renderComparePipeline);
    renderComparePipeline();
  }
}
