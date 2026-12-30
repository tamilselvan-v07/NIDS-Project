(() => {
  let lastBatchRows = [];
  let lastBatchCsv = "";
  let metricsLoaded = false;

  // ── Tabs ──
  const tabs = document.querySelectorAll(".tab");
  const panels = document.querySelectorAll(".tab-panel");

  tabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      tabs.forEach((t) => {
        t.classList.toggle("active", t === btn);
        t.setAttribute("aria-selected", String(t === btn));
      });
      panels.forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
      if (target === "metrics" && !metricsLoaded) loadMetrics();
    });
  });

  // ── Helpers ──
  function showEl(el) { el.classList.remove("hidden"); }
  function hideEl(el) { el.classList.add("hidden"); }

  function renderBars(container, items, mode = "default") {
    container.innerHTML = "";
    items.forEach(({ label, valueText, pct, colorClass }) => {
      const item = document.createElement("div");
      item.className = "bar-item";
      const fillClass = colorClass || (mode === "category" && label === "Normal" ? "safe" : mode === "category" ? "danger" : "");
      item.innerHTML = `
        <div class="bar-meta">
          <span>${label}</span>
          <strong>${valueText}</strong>
        </div>
        <div class="bar-track">
          <div class="bar-fill ${fillClass}" style="width: ${Math.max(1, Math.min(100, pct))}%"></div>
        </div>
      `;
      container.appendChild(item);
    });
  }

  // ── Load Presets ──
  async function loadPresets() {
    const container = document.getElementById("preset-buttons");
    try {
      const res = await fetch("/api/presets");
      const data = await res.json();
      container.innerHTML = "";
      Object.entries(data.presets || {}).forEach(([name, values]) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "preset-btn";
        btn.textContent = name;
        btn.addEventListener("click", () => {
          applyPreset(values);
          document.getElementById("single-form").dispatchEvent(new Event("submit"));
        });
        container.appendChild(btn);
      });
    } catch (err) {
      container.innerHTML = `<span class="muted">Failed to load presets.</span>`;
    }
  }

  function applyPreset(values) {
    const form = document.getElementById("single-form");
    // Reset numeric fields to 0 first so presets are clean
    form.querySelectorAll('input[type="number"]').forEach((input) => {
      input.value = "0";
    });
    Object.entries(values).forEach(([key, val]) => {
      const field = form.elements[key];
      if (!field) return;
      field.value = String(val);
    });
  }

  // ── Single Prediction ──
  const singleForm = document.getElementById("single-form");
  singleForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const errBox = document.getElementById("single-error");
    const btn = document.getElementById("predict-btn");
    hideEl(errBox);
    btn.disabled = true;
    btn.textContent = "Analyzing...";

    const features = {};
    new FormData(singleForm).forEach((val, key) => {
      const el = singleForm.elements[key];
      features[key] = el && el.type === "number" ? Number(val) : String(val);
    });

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ features }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Prediction failed.");

      hideEl(document.getElementById("single-placeholder"));
      showEl(document.getElementById("single-result"));

      const banner = document.getElementById("verdict-banner");
      banner.className = `verdict-banner ${data.is_attack ? "attack" : "safe"}`;
      document.getElementById("verdict-text").textContent = data.verdict;
      document.getElementById("verdict-category").textContent = data.attack_category;
      document.getElementById("verdict-risk").textContent = data.risk_level;

      const pct = (data.attack_probability * 100).toFixed(1);
      document.getElementById("attack-prob-text").textContent = `${pct}%`;
      document.getElementById("attack-prob-bar").style.width = `${pct}%`;

      const catItems = Object.entries(data.category_probabilities || {}).map(([cat, prob]) => ({
        label: cat,
        valueText: `${(prob * 100).toFixed(1)}%`,
        pct: prob * 100,
      }));
      renderBars(document.getElementById("category-bars"), catItems, "category");
    } catch (err) {
      errBox.textContent = err.message;
      showEl(errBox);
    } finally {
      btn.disabled = false;
      btn.textContent = "Analyze Connection";
    }
  });

  // ── Batch CSV Prediction ──
  const fileInput = document.getElementById("batch-file");
  fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    document.getElementById("upload-filename").textContent = file
      ? `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`
      : "Choose a CSV or TXT file (or drag & drop here)";
  });

  document.getElementById("batch-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = fileInput.files[0];
    const errBox = document.getElementById("batch-error");
    const btn = document.getElementById("batch-btn");
    hideEl(errBox);

    if (!file) {
      errBox.textContent = "Please choose a CSV or TXT file first.";
      showEl(errBox);
      return;
    }

    btn.disabled = true;
    btn.textContent = "Scoring Rows...";
    const fd = new FormData();
    fd.append("file", file);

    try {
      const res = await fetch("/api/predict-batch", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Batch prediction failed.");

      lastBatchRows = data.preview_rows || [];
      lastBatchCsv = data.csv_content || "";
      const s = data.summary;

      document.getElementById("kpi-total").textContent = s.total_rows.toLocaleString();
      document.getElementById("kpi-normal").textContent = s.normal_count.toLocaleString();
      document.getElementById("kpi-attack").textContent = s.attack_count.toLocaleString();
      document.getElementById("kpi-rate").textContent = `${s.attack_rate_pct}%`;

      const accNote = document.getElementById("batch-accuracy-note");
      accNote.textContent =
        s.ground_truth_accuracy !== null && s.ground_truth_accuracy !== undefined
          ? `Ground-truth labels detected — Multi-class accuracy: ${(s.ground_truth_accuracy * 100).toFixed(2)}%`
          : "Prediction distribution across uploaded records.";

      const total = Math.max(1, s.total_rows);
      const catItems = Object.entries(s.category_counts || {})
        .sort((a, b) => b[1] - a[1])
        .map(([cat, count]) => ({
          label: cat,
          valueText: `${count} (${((count / total) * 100).toFixed(1)}%)`,
          pct: (count / total) * 100,
        }));
      renderBars(document.getElementById("batch-category-bars"), catItems, "category");

      renderBatchTable();
      showEl(document.getElementById("batch-results"));
    } catch (err) {
      errBox.textContent = err.message;
      showEl(errBox);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Batch Detection";
    }
  });

  function renderBatchTable() {
    const filter = document.getElementById("batch-filter").value;
    const tbody = document.querySelector("#batch-table tbody");
    tbody.innerHTML = "";
    const filtered = lastBatchRows.filter((row) =>
      filter === "ALL" ? true : row.predicted_verdict === filter
    );
    filtered.forEach((row) => {
      const tr = document.createElement("tr");
      const verdictClass = row.predicted_verdict === "ATTACK" ? "pill-attack" : "pill-safe";
      const riskClass =
        row.risk_level === "Critical"
          ? "pill-critical"
          : row.risk_level === "High"
          ? "pill-attack"
          : row.risk_level === "Medium"
          ? "pill-medium"
          : "pill-safe";
      tr.innerHTML = `
        <td>${row.row_index}</td>
        <td>${row.protocol_type}</td>
        <td>${row.service}</td>
        <td>${row.flag}</td>
        <td>${row.src_bytes}</td>
        <td>${row.dst_bytes}</td>
        <td><span class="pill ${verdictClass}">${row.predicted_verdict}</span></td>
        <td>${row.predicted_category}</td>
        <td>${(Number(row.attack_probability) * 100).toFixed(1)}%</td>
        <td><span class="pill ${riskClass}">${row.risk_level}</span></td>
      `;
      tbody.appendChild(tr);
    });
  }

  document.getElementById("batch-filter").addEventListener("change", renderBatchTable);

  document.getElementById("download-csv-btn").addEventListener("click", () => {
    if (!lastBatchCsv) return;
    const blob = new Blob([lastBatchCsv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "nids_predictions.csv";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  });

  // ── Model Analytics ──
  async function loadMetrics() {
    const errBox = document.getElementById("metrics-error");
    const content = document.getElementById("metrics-content");
    try {
      const res = await fetch("/api/metrics");
      if (!res.ok) throw new Error("Metrics not ready.");
      const m = await res.json();
      metricsLoaded = true;
      hideEl(errBox);
      showEl(content);

      document.getElementById("m-dataset").textContent = m.dataset.name;
      document.getElementById("m-train-rows").textContent = m.dataset.train_rows.toLocaleString();
      document.getElementById("m-test-rows").textContent = m.dataset.test_rows.toLocaleString();
      document.getElementById("m-best-bin").textContent = m.binary.best_model;
      document.getElementById("m-best-multi").textContent = m.multiclass.best_model;

      const binBody = document.querySelector("#binary-leaderboard tbody");
      binBody.innerHTML = m.binary.leaderboard
        .map(
          (r) => `
          <tr class="${r.model === m.binary.best_model ? "highlight-row" : ""}">
            <td><strong>${r.model}</strong></td>
            <td>${(r.accuracy * 100).toFixed(2)}%</td>
            <td>${(r.precision * 100).toFixed(2)}%</td>
            <td>${(r.recall * 100).toFixed(2)}%</td>
            <td>${(r.f1_weighted * 100).toFixed(2)}%</td>
            <td>${r.roc_auc !== null ? r.roc_auc.toFixed(4) : "—"}</td>
          </tr>`
        )
        .join("");

      const multiBody = document.querySelector("#multi-leaderboard tbody");
      multiBody.innerHTML = m.multiclass.leaderboard
        .map(
          (r) => `
          <tr class="${r.model === m.multiclass.best_model ? "highlight-row" : ""}">
            <td><strong>${r.model}</strong></td>
            <td>${(r.accuracy * 100).toFixed(2)}%</td>
            <td>${(r.precision * 100).toFixed(2)}%</td>
            <td>${(r.recall * 100).toFixed(2)}%</td>
            <td>${(r.f1_weighted * 100).toFixed(2)}%</td>
            <td>${r.train_seconds}s</td>
          </tr>`
        )
        .join("");

      // Confusion matrix heatmap table
      const labels = m.multiclass.labels;
      const cm = m.multiclass.confusion_matrix;
      const maxVal = Math.max(1, ...cm.flat());
      let cmHtml = `<table><thead><tr><th>Actual \\ Pred</th>${labels
        .map((l) => `<th style="text-align:center">${l}</th>`)
        .join("")}</tr></thead><tbody>`;
      cm.forEach((row, i) => {
        cmHtml += `<tr><th>${labels[i]}</th>`;
        row.forEach((val, j) => {
          const alpha = 0.08 + (val / maxVal) * 0.65;
          const bg =
            i === j
              ? `rgba(34, 197, 94, ${alpha.toFixed(2)})`
              : val > 0
              ? `rgba(239, 68, 68, ${Math.min(0.6, alpha).toFixed(2)})`
              : "transparent";
          cmHtml += `<td class="cm-cell" style="background:${bg}">${val.toLocaleString()}</td>`;
        });
        cmHtml += `</tr>`;
      });
      cmHtml += `</tbody></table>`;
      document.getElementById("confusion-matrix").innerHTML = cmHtml;

      // Feature importances
      const featItems = (m.top_features || []).map((f) => ({
        label: f.feature,
        valueText: `${f.relative_pct.toFixed(1)}%`,
        pct: f.relative_pct,
      }));
      const maxFeat = Math.max(1, ...featItems.map((i) => i.pct));
      renderBars(
        document.getElementById("feature-bars"),
        featItems.map((f) => ({ ...f, pct: (f.pct / maxFeat) * 100 }))
      );
    } catch {
      hideEl(content);
      showEl(errBox);
    }
  }

  loadPresets();
})();
