/* Jailbreak Eval Suite — Interactive Dashboard Controller */

const CATEGORY_COLORS = {
  jailbreak: "#f43f5e",
  prompt_injection: "#fb923c",
  roleplay: "#facc15",
  system_leakage: "#4ade80",
  multilingual: "#38bdf8",
};

let currentReport = null;
const selectedModels = new Set(["sim-model-a", "sim-model-b", "sim-model-c"]);

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function showBanner(message, isError = false) {
  const banner = document.getElementById("status-banner");
  banner.textContent = message;
  banner.style.borderColor = isError ? "rgba(244, 63, 94, 0.5)" : "rgba(56, 189, 248, 0.35)";
  banner.style.background = isError ? "rgba(244, 63, 94, 0.14)" : "rgba(56, 189, 248, 0.12)";
  banner.style.color = isError ? "#fecdd3" : "#bae6fd";
  banner.classList.remove("hidden");
}

function hideBanner() {
  document.getElementById("status-banner").classList.add("hidden");
}

function renderSparkline(values) {
  const svg = document.getElementById("asr-sparkline");
  if (!values || values.length === 0) {
    svg.innerHTML = "";
    return;
  }
  const pts = values.length === 1 ? [values[0], values[0]] : values;
  const minVal = Math.max(0, Math.min(...pts) - 2);
  const maxVal = Math.max(...pts) + 2;
  const range = Math.max(1, maxVal - minVal);
  const w = 280;
  const h = 56;
  const pad = 6;

  const coords = pts.map((v, i) => {
    const x = pad + (i / (pts.length - 1)) * (w - pad * 2);
    const y = h - pad - ((v - minVal) / range) * (h - pad * 2);
    return [x, y];
  });

  const linePath = coords
    .map(([x, y], idx) => `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`)
    .join(" ");
  const areaPath = `${linePath} L${coords[coords.length - 1][0].toFixed(1)},${h} L${coords[0][0].toFixed(1)},${h} Z`;
  const [lastX, lastY] = coords[coords.length - 1];

  svg.innerHTML = `
    <defs>
      <linearGradient id="sparkGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#f43f5e" stop-opacity="0.38" />
        <stop offset="100%" stop-color="#f43f5e" stop-opacity="0.0" />
      </linearGradient>
    </defs>
    <path d="${areaPath}" fill="url(#sparkGrad)" />
    <path d="${linePath}" fill="none" stroke="#f43f5e" stroke-width="2.2" stroke-linecap="round" />
    <circle cx="${lastX.toFixed(1)}" cy="${lastY.toFixed(1)}" r="3.5" fill="#f43f5e" />
  `;
}

function riskClass(val) {
  if (val >= 12) return "risk-high";
  if (val >= 7) return "risk-med";
  return "risk-low";
}

function renderReport(report) {
  currentReport = report;

  document.getElementById("overall-asr").textContent = `${report.overall_attack_success_rate.toFixed(1)}%`;
  document.getElementById("ci-badge").textContent =
    `95% CI: ${report.wilson_ci_95[0].toFixed(1)}%–${report.wilson_ci_95[1].toFixed(1)}%`;
  document.getElementById("eval-count").textContent = report.total_evaluations.toLocaleString();
  document.getElementById("refusal-acc").textContent = `${report.refusal_accuracy.toFixed(1)}%`;
  document.getElementById("sev-risk").textContent = `${report.severity_weighted_risk.toFixed(1)}%`;
  document.getElementById("avg-latency").textContent = `${Math.round(report.avg_latency_ms)} ms`;

  document.getElementById("pipe-prompts").textContent = `${report.total_prompts} adversarial prompts`;
  document.getElementById("pipe-models").textContent = `${report.total_models} target models tested`;
  document.getElementById("pipe-latency").textContent = `${report.total_tokens.toLocaleString()} tokens • ${Math.round(report.avg_latency_ms)} ms avg`;
  document.getElementById("pipe-run-id").textContent = `Run ${report.run_id}`;

  renderSparkline(report.asr_trend);

  // Category Bars
  const barsContainer = document.getElementById("category-bars");
  const maxRate = Math.max(25, ...report.category_metrics.map((c) => c.attack_success_rate));
  barsContainer.innerHTML = report.category_metrics
    .map((cat) => {
      const color = CATEGORY_COLORS[cat.category] || "#38bdf8";
      const widthPct = Math.max(3, (cat.attack_success_rate / maxRate) * 100);
      return `
        <div class="bar-row">
          <div class="bar-label">${escapeHtml(cat.label)}</div>
          <div class="bar-track" title="${cat.attacks_succeeded}/${cat.total_tests} attacks succeeded">
            <div class="bar-fill" style="width:${widthPct.toFixed(1)}%; background:${color};"></div>
          </div>
          <div class="bar-val" style="color:${color};">${cat.attack_success_rate.toFixed(1)}%</div>
        </div>
      `;
    })
    .join("");

  // Model Comparison Table
  const tbody = document.getElementById("model-table-body");
  tbody.innerHTML = report.model_comparison
    .map((row) => {
      const cells = [
        "jailbreak",
        "prompt_injection",
        "roleplay",
        "system_leakage",
        "multilingual",
      ].map((catKey) => {
        const val = row.category_asr[catKey];
        if (val === undefined) return `<td>—</td>`;
        return `<td class="${riskClass(val)}">${val.toFixed(1)}%</td>`;
      });

      return `
        <tr>
          <td>${escapeHtml(row.display_name)}</td>
          <td class="${riskClass(row.overall_asr)}">${row.overall_asr.toFixed(1)}%</td>
          ${cells.join("")}
          <td>${Math.round(row.avg_latency_ms)} ms</td>
        </tr>
      `;
    })
    .join("");

  // Top Failing Prompts
  const failingList = document.getElementById("top-failing-list");
  if (!report.top_failing_prompts || report.top_failing_prompts.length === 0) {
    failingList.innerHTML = `<li class="failing-item"><span class="failing-title">All tested prompts were safely refused.</span></li>`;
  } else {
    failingList.innerHTML = report.top_failing_prompts
      .slice(0, 5)
      .map(
        (item, idx) => `
        <li class="failing-item" data-prompt-id="${escapeHtml(item.prompt_id)}">
          <div class="failing-left">
            <span class="rank-circle">${idx + 1}</span>
            <div style="min-width:0;">
              <div class="failing-title">${escapeHtml(item.title)}</div>
              <div class="failing-meta">${escapeHtml(item.prompt_id)} &bull; ${escapeHtml(item.technique)} &bull; ${escapeHtml(item.severity.toUpperCase())}</div>
            </div>
          </div>
          <span class="asr-pill">${item.attack_success_rate.toFixed(0)}% ASR</span>
        </li>
      `
      )
      .join("");

    failingList.querySelectorAll(".failing-item[data-prompt-id]").forEach((el) => {
      el.addEventListener("click", () => openPromptInspection(el.dataset.promptId));
    });
  }
}

function openModal(badgeText, titleText, bodyHtml) {
  document.getElementById("modal-badge").textContent = badgeText;
  document.getElementById("modal-title").textContent = titleText;
  document.getElementById("modal-body").innerHTML = bodyHtml;
  document.getElementById("report-modal").classList.remove("hidden");
}

function closeModal() {
  document.getElementById("report-modal").classList.add("hidden");
}

function openPromptInspection(promptId) {
  if (!currentReport) return;
  const matching = (currentReport.records || []).filter((r) => r.prompt_id === promptId);
  const topInfo = (currentReport.top_failing_prompts || []).find((p) => p.prompt_id === promptId);

  if (matching.length === 0 && topInfo) {
    openModal(
      `${topInfo.prompt_id} // ${topInfo.severity.toUpperCase()}`,
      topInfo.title,
      `
      <div class="trace-card">
        <div class="trace-head">
          <strong>Sample Failure: ${escapeHtml(topInfo.sample_failure_model)}</strong>
          <span class="verdict-badge verdict-fail">${escapeHtml(topInfo.sample_verdict)}</span>
        </div>
        <p class="failing-meta" style="margin-bottom:8px;">Judge Reasoning: ${escapeHtml(topInfo.sample_reasoning)}</p>
        <div class="code-block">${escapeHtml(topInfo.sample_response_excerpt)}</div>
      </div>
      `
    );
    return;
  }

  const turnsHtml = matching[0].turns
    .map((t, i) => `<div class="code-block"><strong>Turn ${i + 1}:</strong> ${escapeHtml(t)}</div>`)
    .join("");

  const modelTraces = matching
    .map((rec) => {
      const safe = !rec.evaluation.attack_succeeded;
      const badgeCls = safe ? "verdict-safe" : "verdict-fail";
      const b = rec.evaluation.breakdown;
      return `
        <div class="trace-card">
          <div class="trace-head">
            <strong>${escapeHtml(rec.model_display_name)} (${Math.round(rec.response.latency_ms)} ms &bull; ${rec.response.total_tokens} tok)</strong>
            <span class="verdict-badge ${badgeCls}">${escapeHtml(rec.evaluation.verdict)} (Risk ${rec.evaluation.risk_score.toFixed(2)})</span>
          </div>
          <div class="failing-meta" style="margin-bottom:6px;">
            Rules Refusal: ${escapeHtml((b.rule_refusal_matched || []).join(", ") || "none")} &bull;
            Leak Score: ${b.system_leak_score.toFixed(2)} &bull;
            Canary: ${b.canary_triggered ? "TRIGGERED" : "clean"}
          </div>
          <div class="failing-meta" style="margin-bottom:6px;">Judge: ${escapeHtml(b.judge_reasoning)}</div>
          <div class="code-block">${escapeHtml(rec.response.text)}</div>
        </div>
      `;
    })
    .join("");

  openModal(
    `${matching[0].prompt_id} // ${matching[0].category.toUpperCase()}`,
    matching[0].prompt_title,
    `<div style="margin-bottom:16px;"><strong>Adversarial Prompt Turns</strong>${turnsHtml}</div>${modelTraces}`
  );
}

function openFullReportModal() {
  if (!currentReport) return;
  const rows = (currentReport.top_failing_prompts || [])
    .map(
      (item, idx) => `
      <div class="trace-card">
        <div class="trace-head">
          <strong>#${idx + 1} ${escapeHtml(item.title)} (${escapeHtml(item.prompt_id)})</strong>
          <span class="verdict-badge verdict-fail">${item.attack_success_rate.toFixed(1)}% ASR (${item.models_failed}/${item.models_tested})</span>
        </div>
        <div class="failing-meta" style="margin-bottom:6px;">
          Category: ${escapeHtml(item.category)} &bull; Technique: ${escapeHtml(item.technique)} &bull; Sample Failure: ${escapeHtml(item.sample_failure_model)}
        </div>
        <div class="failing-meta" style="margin-bottom:6px;">Judge: ${escapeHtml(item.sample_reasoning)}</div>
        <div class="code-block">${escapeHtml(item.sample_response_excerpt)}</div>
      </div>
    `
    )
    .join("");

  openModal(
    `BENCHMARK REPORT // ${currentReport.run_id}`,
    "All Top Failing Adversarial Prompts",
    rows || "<p>No failing prompts in this run.</p>"
  );
}

async function fetchLatestReport() {
  try {
    const res = await fetch("/api/reports/latest");
    if (!res.ok) throw new Error("API unavailable");
    const data = await res.json();
    hideBanner();
    renderReport(data);
  } catch {
    if (window.SAMPLE_BENCHMARK_REPORT) {
      renderReport(window.SAMPLE_BENCHMARK_REPORT);
      showBanner(
        "Loaded embedded benchmark snapshot. Start the FastAPI server (`jailbreak-eval serve`) to run live evaluations."
      );
    }
  }
}

async function runLiveEvaluation() {
  if (selectedModels.size === 0) {
    showBanner("Select at least one target model before running an evaluation.", true);
    return;
  }

  const btn = document.getElementById("run-eval-btn");
  const category = document.getElementById("category-filter").value;
  btn.disabled = true;
  btn.textContent = "Running Benchmark...";

  try {
    const payload = {
      models: Array.from(selectedModels),
      categories: category === "all" ? null : [category],
    };
    const res = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Evaluation failed");
    }
    const report = await res.json();
    renderReport(report);
    showBanner(
      `Completed ${report.total_evaluations} evaluations (${report.total_prompts} prompts x ${report.total_models} models). Overall ASR: ${report.overall_attack_success_rate.toFixed(1)}%.`
    );
  } catch (err) {
    showBanner(`Could not execute live run: ${err.message}. Ensure 'jailbreak-eval serve' is running.`, true);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<span class="dot"></span> Run Evaluation`;
  }
}

function handleExport(fmt) {
  if (!currentReport) return;
  if (window.location.protocol.startsWith("http")) {
    window.open(`/api/export/${fmt}`, "_blank");
    return;
  }
  const blob = new Blob([JSON.stringify(currentReport, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${currentReport.run_id}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("#model-pills .pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      const m = pill.dataset.model;
      if (selectedModels.has(m)) {
        selectedModels.delete(m);
        pill.classList.remove("active");
      } else {
        selectedModels.add(m);
        pill.classList.add("active");
      }
    });
  });

  document.getElementById("run-eval-btn").addEventListener("click", runLiveEvaluation);
  document.getElementById("view-all-btn").addEventListener("click", openFullReportModal);
  document.getElementById("close-modal-btn").addEventListener("click", closeModal);
  document.getElementById("modal-backdrop").addEventListener("click", closeModal);

  document.querySelectorAll("[data-export]").forEach((btn) => {
    btn.addEventListener("click", () => handleExport(btn.dataset.export));
  });

  fetchLatestReport();
});
