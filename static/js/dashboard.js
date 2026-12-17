/* Client controller for AI-Powered Retail Store Intelligence Platform */

const state = {
  filterOptions: null,
  overviewData: null,
  inventoryItems: [],
  recommendations: null,
  alertsData: null,
  health: null,
};

function getFilters() {
  return {
    date_start: document.getElementById("filterDateStart").value || "",
    date_end: document.getElementById("filterDateEnd").value || "",
    store_id: document.getElementById("filterStore").value || "ALL",
    product_id: document.getElementById("filterProduct").value || "ALL",
    category: document.getElementById("filterCategory").value || "ALL",
    region: document.getElementById("filterRegion").value || "ALL",
  };
}

function toQueryString(params) {
  const sp = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== null && v !== undefined && String(v).trim() !== "") {
      sp.append(k, v);
    }
  });
  return sp.toString();
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  if (res.status === 401) {
    window.location.href = "/login";
    throw new Error("Session expired. Redirecting to sign in...");
  }
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

function showBanner(msg) {
  const el = document.getElementById("globalErrorBanner");
  if (!msg) {
    el.classList.add("d-none");
    el.textContent = "";
  } else {
    el.classList.remove("d-none");
    el.textContent = msg;
  }
}

function populateSelect(id, values, includeAll = true, allLabel = "All") {
  const sel = document.getElementById(id);
  const prev = sel.value;
  sel.innerHTML = "";
  if (includeAll) {
    const opt = document.createElement("option");
    opt.value = "ALL";
    opt.textContent = allLabel;
    sel.appendChild(opt);
  }
  values.forEach((v) => {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    sel.appendChild(opt);
  });
  if (prev && [...sel.options].some((o) => o.value === prev)) {
    sel.value = prev;
  }
}

async function loadInitialMeta() {
  const [health, filters, me] = await Promise.all([
    apiFetch("/api/health"),
    apiFetch("/api/filters"),
    apiFetch("/api/auth/me"),
  ]);
  state.health = health;
  state.filterOptions = filters;
  if (me && me.user) {
    document.getElementById("userProfileBadge").textContent = `${me.user.full_name} (${me.user.role})`;
  }

  const audit = health.audit;
  document.getElementById("headerDatasetMeta").textContent =
    `${audit.source_filename} • ${audit.row_count.toLocaleString()} rows • ${audit.date_min} to ${audit.date_max}`;
  document.getElementById("assistantModeBadge").textContent = health.assistant.active_mode;

  // Render audit modal content
  document.getElementById("auditModalBody").innerHTML = `
    <p><strong>Source File:</strong> <code>${audit.source_path}</code></p>
    <ul>
      <li><strong>Rows / Columns:</strong> ${audit.row_count.toLocaleString()} rows &times; ${audit.column_count} required columns (0 missing cells, ${audit.exact_duplicate_rows} exact duplicate rows).</li>
      <li><strong>Date Coverage:</strong> ${audit.date_min} to ${audit.date_max} (${audit.unique_dates} unique dates).</li>
      <li><strong>Stores &amp; Products:</strong> ${audit.store_count} stores (${filters.stores.join(", ")}), ${audit.product_count} products (${filters.products[0]}..${filters.products[filters.products.length - 1]}).</li>
      <li><strong>Stock-Capped Days:</strong> ${audit.stock_capped_rows} rows (${audit.stock_capped_pct}%) where <code>Units Sold == Inventory Level</code> (sales may understate unconstrained demand).</li>
      <li><strong>CSV Structure Note:</strong> Category &amp; Region vary by date per store-product in this dataset.</li>
      <li><strong>Target Leakage Prevention:</strong> The CSV's <code>Demand Forecast</code> column is excluded from all ML features.</li>
      <li><strong>Unavailable Secondary Data:</strong> ${audit.missing_secondary_fields.join("; ")}.</li>
    </ul>
  `;

  document.getElementById("filterDateStart").value = filters.date_min;
  document.getElementById("filterDateStart").min = filters.date_min;
  document.getElementById("filterDateStart").max = filters.date_max;
  document.getElementById("filterDateEnd").value = filters.date_max;
  document.getElementById("filterDateEnd").min = filters.date_min;
  document.getElementById("filterDateEnd").max = filters.date_max;

  populateSelect("filterStore", filters.stores, true, "All Stores");
  populateSelect("filterProduct", filters.products, true, "All Products");
  populateSelect("filterCategory", filters.categories, true, "All Categories");
  populateSelect("filterRegion", filters.regions, true, "All Regions");

  populateSelect("fcStore", filters.stores, false);
  populateSelect("fcProduct", filters.products, false);
  populateSelect("wiStore", filters.stores, true, "All Stores");
  populateSelect("wiProduct", filters.products, true, "All Products");
  populateSelect("supProduct", filters.products, false);
  populateSelect("supCompareProduct", filters.products, true, "All Products");

  document.getElementById("plansCoverageStats").innerHTML =
    `<div>Stores: <strong>${audit.store_count}</strong> &bull; Products: <strong>${audit.product_count}</strong></div>` +
    `<div>Categories: <strong>${audit.categories.join(", ")}</strong></div>` +
    `<div>Historical Span: <strong>${audit.date_min}</strong> to <strong>${audit.date_max}</strong></div>`;
}

async function refreshFilteredViews() {
  showBanner(null);
  const qs = toQueryString(getFilters());
  const lt = document.getElementById("recLeadTime").value || 3;
  const sf = document.getElementById("recSafetyDays").value || 1.5;
  const tc = document.getElementById("recTargetCover").value || 7;

  const [overview, inv, recs, alerts] = await Promise.all([
    apiFetch(`/api/overview?${qs}`),
    apiFetch(`/api/inventory?${qs}&lead_time_days=${lt}&safety_days=${sf}&target_cover_days=${tc}`),
    apiFetch(`/api/recommendations?${qs}&lead_time_days=${lt}&safety_days=${sf}&target_cover_days=${tc}`),
    apiFetch(`/api/alerts?${qs}`),
  ]);

  state.overviewData = overview;
  state.inventoryItems = inv.items;
  state.recommendations = recs;
  state.alertsData = alerts;

  renderOverview(overview);
  renderInventoryTable();
  renderRecommendations(recs);
  renderAlerts(alerts);
}

function renderOverview(data) {
  const kpiRow = document.getElementById("overviewKpiRow");
  if (data.empty) {
    kpiRow.innerHTML = `<div class="col-12"><div class="alert alert-info mb-0">${data.message}</div></div>`;
    Plotly.purge("chartOverviewTrend");
    Plotly.purge("chartCategoryRegion");
    Plotly.purge("chartDrivers");
    return;
  }

  const k = data.kpis;
  kpiRow.innerHTML = `
    <div class="col-6 col-md-4 col-xl-2">
      <div class="kpi-card">
        <div class="kpi-label">Total Units Sold</div>
        <div class="kpi-value">${k.total_units_sold.toLocaleString()}</div>
        <div class="kpi-sub">${k.avg_daily_units_sold.toLocaleString()} u/day (${k.unique_days}d)</div>
      </div>
    </div>
    <div class="col-6 col-md-4 col-xl-2">
      <div class="kpi-card">
        <div class="kpi-label">Est. Gross Revenue*</div>
        <div class="kpi-value">$${Math.round(k.estimated_gross_revenue).toLocaleString()}</div>
        <div class="kpi-sub">Listed price net of discount</div>
      </div>
    </div>
    <div class="col-6 col-md-4 col-xl-2">
      <div class="kpi-card">
        <div class="kpi-label">Snapshot Inventory</div>
        <div class="kpi-value">${k.snapshot_inventory_units.toLocaleString()}</div>
        <div class="kpi-sub">As of ${k.snapshot_date} (${k.snapshot_pairs} pairs)</div>
      </div>
    </div>
    <div class="col-6 col-md-4 col-xl-2">
      <div class="kpi-card">
        <div class="kpi-label">Critical Low Cover</div>
        <div class="kpi-value text-danger">${k.critical_low_stock_count}</div>
        <div class="kpi-sub">Watch: ${k.watch_stock_count} pairs</div>
      </div>
    </div>
    <div class="col-6 col-md-4 col-xl-2">
      <div class="kpi-card">
        <div class="kpi-label">Excess / Slow-Moving</div>
        <div class="kpi-value text-primary">${k.excess_slow_moving_count}</div>
        <div class="kpi-sub">High days-of-cover items</div>
      </div>
    </div>
    <div class="col-6 col-md-4 col-xl-2">
      <div class="kpi-card">
        <div class="kpi-label">Stock-Capped Rows</div>
        <div class="kpi-value">${k.stock_capped_rows}</div>
        <div class="kpi-sub">Sold = Inventory Level</div>
      </div>
    </div>
  `;

  renderOverviewTrendChart(data.daily_trend);

  // Category & Region stacked/grouped bars
  const cats = data.drivers.category || [];
  const regs = data.drivers.region || [];
  Plotly.newPlot(
    "chartCategoryRegion",
    [
      {
        x: cats.map((c) => c.label),
        y: cats.map((c) => c.total_units_sold),
        name: "By Category",
        type: "bar",
        marker: { color: "#2563eb" },
      },
      {
        x: regs.map((r) => r.label),
        y: regs.map((r) => r.total_units_sold),
        name: "By Region",
        type: "bar",
        marker: { color: "#0ea5e9" },
      },
    ],
    {
      barmode: "group",
      margin: { t: 20, r: 20, b: 45, l: 55 },
      yaxis: { title: "Total Units Sold" },
      legend: { orientation: "h", y: 1.12 },
    },
    { responsive: true }
  );

  renderDriverChart();
}

function renderOverviewTrendChart(trend) {
  const showCsvFc = document.getElementById("toggleCsvForecast").checked;
  const traces = [
    {
      x: trend.map((d) => d.date),
      y: trend.map((d) => d.units_sold),
      name: "Units Sold (Observed)",
      type: "scatter",
      mode: "lines",
      line: { color: "#1d4ed8", width: 2 },
    },
    {
      x: trend.map((d) => d.date),
      y: trend.map((d) => d.inventory_level),
      name: "Inventory Level (Observed)",
      type: "scatter",
      mode: "lines",
      line: { color: "#0f766e", width: 1.5, dash: "dot" },
    },
  ];
  if (showCsvFc) {
    traces.push({
      x: trend.map((d) => d.date),
      y: trend.map((d) => d.csv_demand_forecast),
      name: "CSV Demand Forecast (Ref Only)",
      type: "scatter",
      mode: "lines",
      line: { color: "#9333ea", width: 1.5, dash: "dash" },
    });
  }
  Plotly.newPlot(
    "chartOverviewTrend",
    traces,
    {
      margin: { t: 15, r: 20, b: 40, l: 55 },
      yaxis: { title: "Units" },
      legend: { orientation: "h", y: 1.12 },
      hovermode: "x unified",
    },
    { responsive: true }
  );
}

function renderDriverChart() {
  if (!state.overviewData || state.overviewData.empty) return;
  const key = document.getElementById("driverSelector").value;
  const rows = state.overviewData.drivers[key] || [];
  Plotly.newPlot(
    "chartDrivers",
    [
      {
        x: rows.map((r) => r.label),
        y: rows.map((r) => r.avg_units_sold),
        text: rows.map((r) => `${r.avg_units_sold} u/row (${r.records.toLocaleString()} rows)`),
        type: "bar",
        marker: { color: "#4f46e5" },
      },
    ],
    {
      margin: { t: 20, r: 20, b: 50, l: 55 },
      yaxis: { title: "Avg Units Sold / Record" },
    },
    { responsive: true }
  );
}

function renderInventoryTable() {
  const query = document.getElementById("inventorySearch").value.trim().toLowerCase();
  const riskFilter = document.getElementById("inventoryRiskFilter").value;
  const tbody = document.getElementById("inventoryTableBody");

  const rows = state.inventoryItems.filter((r) => {
    if (riskFilter !== "ALL" && r.risk_status !== riskFilter) return false;
    if (!query) return true;
    return `${r.store_id} ${r.product_id} ${r.latest_category} ${r.latest_region} ${r.reason}`
      .toLowerCase()
      .includes(query);
  });

  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="12" class="text-center text-muted py-4">No inventory records match the current filters.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td class="fw-semibold">${r.store_id}</td>
        <td class="fw-semibold">${r.product_id}</td>
        <td>${r.snapshot_date}</td>
        <td>${r.latest_category} / ${r.latest_region}</td>
        <td class="text-end">${r.current_inventory.toLocaleString()}</td>
        <td class="text-end">${r.avg_7d_sold}</td>
        <td class="text-end">${r.avg_30d_sold}</td>
        <td class="text-end"><span class="provenance-badge prov-estimate">${r.next_day_forecast}</span></td>
        <td class="text-end">${r.days_of_cover}</td>
        <td><span class="risk-badge risk-${r.risk_status}">${r.risk_status.replaceAll("_", " ")}</span></td>
        <td class="text-end fw-semibold">${r.suggested_reorder_qty.toLocaleString()}</td>
        <td class="small text-muted">${r.reason}</td>
      </tr>`
    )
    .join("");
}

async function loadModelMetrics() {
  const data = await apiFetch("/api/forecasts/metrics");
  const sp = data.split_info;
  document.getElementById("splitDatesText").textContent =
    `Target: ${sp.target_column} | Train: ${sp.train_start}..${sp.train_end} (${sp.train_rows.toLocaleString()}) | ` +
    `Val: ${sp.val_start}..${sp.val_end} (${sp.val_rows.toLocaleString()}) | ` +
    `Test: ${sp.test_start}..${sp.test_end} (${sp.test_rows.toLocaleString()}). ${sp.leakage_guard}`;

  document.getElementById("modelMetricsBody").innerHTML = data.regression_metrics
    .map(
      (m) => `
      <tr>
        <td class="fw-semibold">${m.model_name}</td>
        <td class="small text-muted">${m.feature_scope}</td>
        <td class="text-end">${m.val_mae}</td>
        <td class="text-end">${m.val_rmse}</td>
        <td class="text-end fw-semibold">${m.test_mae}</td>
        <td class="text-end fw-semibold">${m.test_rmse}</td>
      </tr>`
    )
    .join("");

  document.getElementById("lstmStatusNote").textContent = `Deep Learning Status: ${data.lstm_status.message}`;

  const sm = data.stockout_metrics;
  document.getElementById("stockoutMetricsBox").innerHTML = `
    <p class="mb-2"><strong>Label:</strong> ${sm.label_definition}</p>
    <p class="mb-2"><strong>Class Balance (Positive Rate):</strong> Train ${sm.train_positive_rate_pct}%, Val ${sm.val_positive_rate_pct}%, Test ${sm.test_positive_rate_pct}%</p>
    <table class="table table-sm table-bordered mb-1">
      <thead class="table-light"><tr><th>Split</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
      <tbody>
        <tr><td>Validation</td><td>${sm.val_precision}</td><td>${sm.val_recall}</td><td>${sm.val_f1}</td></tr>
        <tr><td>Test</td><td>${sm.test_precision}</td><td>${sm.test_recall}</td><td>${sm.test_f1}</td></tr>
      </tbody>
    </table>
    <small class="text-muted">High variance in synthetic daily sales limits precision; useful as an early-warning triage signal alongside days-of-cover rules.</small>
  `;
}

async function runForecast() {
  const store_id = document.getElementById("fcStore").value;
  const product_id = document.getElementById("fcProduct").value;
  const horizon_days = document.getElementById("fcHorizon").value;
  const model_key = document.getElementById("fcModel").value;
  const holiday_override = document.getElementById("fcHoliday").value;

  const qs = toQueryString({ store_id, product_id, horizon_days, model_key, holiday_override });
  const data = await apiFetch(`/api/forecasts/predict?${qs}`);

  const a = data.assumptions;
  document.getElementById("fcAssumptionsNote").innerHTML =
    `<span class="provenance-badge prov-estimate me-1">Model Forecast</span> ` +
    `<strong>${data.model_name}</strong> (${data.horizon_days}d total est.: <strong>${data.total_predicted_units.toLocaleString()} units</strong>, ` +
    `avg ${data.avg_daily_predicted} u/day). Baseline assumptions: Price $${a.price}, Discount ${a.discount_pct}%, ` +
    `Promo=${a.holiday_promotion}, Weather=${a.weather_condition}. ${a.note}`;

  const hist = data.historical;
  const fc = data.forecast;

  Plotly.newPlot(
    "chartForecast",
    [
      {
        x: hist.map((r) => r.date),
        y: hist.map((r) => r.units_sold),
        name: "Historical Units Sold (Observed)",
        type: "scatter",
        mode: "lines+markers",
        marker: { size: 4 },
        line: { color: "#0f172a", width: 2 },
      },
      {
        x: fc.map((r) => r.date),
        y: fc.map((r) => r.upper_bound),
        name: "Uncertainty Upper (~80%)",
        type: "scatter",
        mode: "lines",
        line: { width: 0 },
        showlegend: false,
      },
      {
        x: fc.map((r) => r.date),
        y: fc.map((r) => r.lower_bound),
        name: "Uncertainty Band (~80% RMSE)",
        type: "scatter",
        mode: "lines",
        fill: "tonexty",
        fillcolor: "rgba(99, 102, 241, 0.16)",
        line: { width: 0 },
      },
      {
        x: fc.map((r) => r.date),
        y: fc.map((r) => r.predicted_units),
        name: `${data.model_name} Forecast`,
        type: "scatter",
        mode: "lines+markers",
        line: { color: "#4f46e5", width: 2.5 },
      },
      {
        x: fc.map((r) => r.date),
        y: fc.map((r) => r.baseline_units),
        name: "30-Day Moving Avg Baseline",
        type: "scatter",
        mode: "lines",
        line: { color: "#64748b", width: 1.5, dash: "dot" },
      },
    ],
    {
      margin: { t: 20, r: 20, b: 40, l: 55 },
      yaxis: { title: "Units / Day" },
      legend: { orientation: "h", y: 1.14 },
      hovermode: "x unified",
    },
    { responsive: true }
  );
}

function renderRecommendations(recs) {
  document.getElementById("recAssumptionsBanner").textContent = recs.assumptions.note;

  const rBody = document.getElementById("reordersBody");
  if (!recs.reorders.length) {
    rBody.innerHTML = `<tr><td colspan="7" class="text-center text-muted py-3">No positive reorder suggestions under current parameters.</td></tr>`;
  } else {
    rBody.innerHTML = recs.reorders.slice(0, 60)
      .map(
        (r, idx) => `
        <tr>
          <td><input type="checkbox" class="reorder-check" data-idx="${idx}" ${r.risk_status === "CRITICAL_LOW_STOCK" ? "checked" : ""}></td>
          <td class="fw-semibold">${r.store_id} / ${r.product_id}</td>
          <td class="text-end">${r.current_inventory.toLocaleString()}</td>
          <td class="text-end">${r.avg_30d_sold}</td>
          <td><span class="risk-badge risk-${r.risk_status}">${r.risk_status.replaceAll("_", " ")}</span></td>
          <td><input type="number" class="form-control form-control-sm reorder-qty-input" data-idx="${idx}" value="${r.suggested_reorder_qty}" min="0" max="100000"></td>
          <td class="small text-muted">${r.reason}</td>
        </tr>`
      )
      .join("");
  }

  const tBody = document.getElementById("transfersBody");
  if (!recs.transfers.length) {
    tBody.innerHTML = `<tr><td colspan="4" class="text-center text-muted py-3">No conservative inter-store transfers found.</td></tr>`;
  } else {
    tBody.innerHTML = recs.transfers.slice(0, 40)
      .map(
        (t) => `
        <tr>
          <td class="fw-semibold">${t.product_id}</td>
          <td>${t.from_store} &rarr; ${t.to_store}</td>
          <td class="text-end fw-semibold">${t.transfer_qty}</td>
          <td class="small text-muted">${t.rationale}</td>
        </tr>`
      )
      .join("");
  }

  const sBody = document.getElementById("slowMovingBody");
  if (!recs.slow_moving.length) {
    sBody.innerHTML = `<tr><td colspan="3" class="text-center text-muted py-3">No excess or slow-moving items flagged.</td></tr>`;
  } else {
    sBody.innerHTML = recs.slow_moving.slice(0, 40)
      .map(
        (s) => `
        <tr>
          <td class="fw-semibold">${s.store_id} / ${s.product_id}</td>
          <td class="text-end">${s.days_of_cover}</td>
          <td class="small text-muted">${s.suggested_action}</td>
        </tr>`
      )
      .join("");
  }
}

async function createPoDraftFromSelected() {
  if (!state.recommendations) return;
  const checks = [...document.querySelectorAll(".reorder-check:checked")];
  if (!checks.length) {
    alert("Select at least one reorder line to save a Purchase Order draft.");
    return;
  }

  const items = [];
  for (const chk of checks) {
    const idx = Number(chk.dataset.idx);
    const rec = state.recommendations.reorders[idx];
    const qtyInput = document.querySelector(`.reorder-qty-input[data-idx="${idx}"]`);
    const qty = parseInt(qtyInput.value, 10) || 0;
    if (qty > 0) {
      items.push({
        store_id: rec.store_id,
        product_id: rec.product_id,
        latest_category: rec.latest_category,
        latest_region: rec.latest_region,
        current_inventory: rec.current_inventory,
        avg_30d_sold: rec.avg_30d_sold,
        order_qty: qty,
        latest_price: rec.latest_price,
        reason: rec.reason,
      });
    }
  }
  if (!items.length) {
    alert("Selected items must have draft order quantities > 0.");
    return;
  }

  await apiFetch("/api/po-drafts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      items,
      lead_time_days: Number(document.getElementById("recLeadTime").value || 3),
      safety_days: Number(document.getElementById("recSafetyDays").value || 1.5),
      target_cover_days: Number(document.getElementById("recTargetCover").value || 7),
      manager_notes: document.getElementById("poManagerNotes").value || "",
    }),
  });

  await loadPoDrafts();
  const tabTrigger = document.querySelector('[data-bs-target="#tab-reports"]');
  bootstrap.Tab.getOrCreateInstance(tabTrigger).show();
}

async function runWhatIf() {
  const payload = {
    store_id: document.getElementById("wiStore").value,
    product_id: document.getElementById("wiProduct").value,
    horizon_days: Number(document.getElementById("wiHorizon").value || 14),
    discount_pct: Number(document.getElementById("wiDiscount").value),
    demand_multiplier_pct: Number(document.getElementById("wiDemandMult").value),
    price_change_pct: Number(document.getElementById("wiPriceDelta").value),
    reorder_allocation_units: Number(document.getElementById("wiReorderAdd").value || 0),
  };

  const res = await apiFetch("/api/what-if", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  const b = res.baseline;
  const s = res.simulated;
  const d = res.delta;

  document.getElementById("whatIfCards").innerHTML = `
    <div class="col-6 col-md-3">
      <div class="kpi-card">
        <div class="kpi-label">Sim Projected Demand</div>
        <div class="kpi-value">${s.projected_demand.toLocaleString()}</div>
        <div class="kpi-sub">vs Base ${b.projected_demand.toLocaleString()} (${d.projected_demand_diff >= 0 ? "+" : ""}${d.projected_demand_diff})</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="kpi-card">
        <div class="kpi-label">Est. Shortfall</div>
        <div class="kpi-value ${s.estimated_shortfall > 0 ? "text-danger" : "text-success"}">${s.estimated_shortfall.toLocaleString()}</div>
        <div class="kpi-sub">vs Base ${b.estimated_shortfall.toLocaleString()} (${d.shortfall_diff >= 0 ? "+" : ""}${d.shortfall_diff})</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="kpi-card">
        <div class="kpi-label">Proj. Ending Stock</div>
        <div class="kpi-value">${s.projected_ending_inventory.toLocaleString()}</div>
        <div class="kpi-sub">vs Base ${b.projected_ending_inventory.toLocaleString()}</div>
      </div>
    </div>
    <div class="col-6 col-md-3">
      <div class="kpi-card">
        <div class="kpi-label">Est. Gross Revenue</div>
        <div class="kpi-value">$${Math.round(s.estimated_gross_revenue).toLocaleString()}</div>
        <div class="kpi-sub">Delta: ${d.estimated_revenue_diff >= 0 ? "+" : ""}$${Math.round(d.estimated_revenue_diff).toLocaleString()}</div>
      </div>
    </div>
  `;

  Plotly.newPlot(
    "chartWhatIf",
    [
      {
        x: ["Projected Demand", "Fulfillable Sales", "Shortfall Risk", "Ending Inventory"],
        y: [b.projected_demand, b.fulfillable_sales, b.estimated_shortfall, b.projected_ending_inventory],
        name: "Baseline",
        type: "bar",
        marker: { color: "#94a3b8" },
      },
      {
        x: ["Projected Demand", "Fulfillable Sales", "Shortfall Risk", "Ending Inventory"],
        y: [s.projected_demand, s.fulfillable_sales, s.estimated_shortfall, s.projected_ending_inventory],
        name: "Simulated Scenario",
        type: "bar",
        marker: { color: "#2563eb" },
      },
    ],
    {
      barmode: "group",
      margin: { t: 20, r: 20, b: 40, l: 55 },
      yaxis: { title: "Units" },
      legend: { orientation: "h", y: 1.12 },
    },
    { responsive: true }
  );
}

async function generateReportPreview() {
  const period = document.getElementById("reportPeriod").value;
  const qs = toQueryString({ ...getFilters(), period, fmt: "json" });
  const rep = await apiFetch(`/api/reports/generate?${qs}`);

  if (rep.empty) {
    document.getElementById("reportSummaryBox").innerHTML = `<div class="alert alert-info mb-0">${rep.note}</div>`;
    document.getElementById("reportNarrativeBox").innerHTML = "";
    document.getElementById("reportTableBody").innerHTML = "";
    return;
  }

  const s = rep.summary;
  document.getElementById("reportSummaryBox").innerHTML =
    `<div class="alert alert-light border py-2 mb-0">` +
    `<strong>${s.period_granularity.toUpperCase()}</strong> (${s.date_start} to ${s.date_end}): ` +
    `Sold <strong>${s.total_units_sold.toLocaleString()}</strong>u | Est. Gross Rev* <strong>$${s.est_gross_revenue.toLocaleString()}</strong>. ` +
    `<span class="text-muted">${s.limitation_note}</span></div>`;

  const narrativeItems = (rep.narrative || []).map((line) => `<li>${line}</li>`).join("");
  document.getElementById("reportNarrativeBox").innerHTML = narrativeItems
    ? `<div class="border rounded p-2 bg-light"><strong>Natural-Language Executive Briefing:</strong><ul class="mb-0 mt-1 ps-3">${narrativeItems}</ul></div>`
    : "";

  document.getElementById("reportTableBody").innerHTML = rep.rows
    .map(
      (r) => `
      <tr>
        <td>${r.period}</td>
        <td class="text-end">${r.units_sold.toLocaleString()}</td>
        <td class="text-end">${r.units_ordered.toLocaleString()}</td>
        <td class="text-end">${r.avg_inventory.toLocaleString()}</td>
        <td class="text-end">$${r.est_gross_revenue.toLocaleString()}</td>
      </tr>`
    )
    .join("");
}

async function loadPoDrafts() {
  const data = await apiFetch("/api/po-drafts");
  const container = document.getElementById("poDraftsList");
  if (!data.drafts.length) {
    container.innerHTML = `<div class="text-muted small py-3">No PO drafts saved yet. Select items in the <strong>Recommendations</strong> tab to create a draft.</div>`;
    return;
  }

  container.innerHTML = data.drafts
    .map((po) => {
      const totalUnits = po.items.reduce((acc, it) => acc + (it.order_qty || 0), 0);
      return `
      <div class="border rounded p-2 bg-light">
        <div class="d-flex justify-content-between align-items-start flex-wrap gap-2">
          <div>
            <strong>${po.po_number}</strong>
            <span class="badge bg-warning text-dark ms-1">${po.status}</span>
            <div class="small text-muted">${po.items.length} line(s) • ${totalUnits.toLocaleString()} units • Supplier &amp; Cost: <em>Not provided in dataset</em></div>
            ${po.manager_notes ? `<div class="small mt-1">Notes: ${po.manager_notes}</div>` : ""}
          </div>
          <div class="d-flex gap-1 flex-wrap">
            <a class="btn btn-outline-secondary btn-sm" href="/api/po-drafts/${po.id}/export?fmt=csv" target="_blank">CSV</a>
            <a class="btn btn-outline-secondary btn-sm" href="/api/po-drafts/${po.id}/export?fmt=html" target="_blank">HTML</a>
            <button class="btn btn-outline-success btn-sm" type="button" onclick="updatePoStatus(${po.id}, 'APPROVED_LOCALLY (Export Only)')">Mark Approved</button>
            <button class="btn btn-outline-danger btn-sm" type="button" onclick="deletePoDraft(${po.id})">Delete</button>
          </div>
        </div>
      </div>`;
    })
    .join("");
}

window.updatePoStatus = async function (poId, status) {
  await apiFetch(`/api/po-drafts/${poId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status }),
  });
  await loadPoDrafts();
};

window.deletePoDraft = async function (poId) {
  await apiFetch(`/api/po-drafts/${poId}`, { method: "DELETE" });
  await loadPoDrafts();
};

function renderAlerts(data) {
  document.getElementById("alertLowCover").value = data.settings.low_cover_days;
  document.getElementById("alertExcessCover").value = data.settings.excess_cover_days;
  document.getElementById("alertDemandPct").value = data.settings.demand_change_pct;

  const activeCount = data.alerts.filter((a) => a.status === "active").length;
  document.getElementById("alertsTabBadge").textContent = activeCount;

  const filterVal = document.getElementById("alertStatusFilter").value;
  const rows = data.alerts.filter((a) => filterVal === "ALL" || a.status === filterVal);
  const tbody = document.getElementById("alertsBody");

  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="8" class="text-center text-muted py-3">No alerts match the selected status filter.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map(
      (a) => `
      <tr>
        <td class="fw-semibold">${a.alert_type}</td>
        <td><span class="badge ${a.severity === "high" ? "bg-danger" : a.severity === "medium" ? "bg-warning text-dark" : "bg-secondary"}">${a.severity}</span></td>
        <td>${a.store_id} / ${a.product_id}</td>
        <td class="text-end">${a.current_inventory}</td>
        <td class="text-end">${a.days_of_cover}</td>
        <td class="small">${a.reason}</td>
        <td><span class="badge bg-light text-dark border">${a.status}</span></td>
        <td class="text-nowrap">
          ${a.status !== "acknowledged" ? `<button class="btn btn-outline-primary btn-sm me-1" type="button" onclick="setAlertState('${a.alert_key}', 'acknowledged')">Acknowledge</button>` : ""}
          ${a.status !== "dismissed" ? `<button class="btn btn-outline-secondary btn-sm me-1" type="button" onclick="setAlertState('${a.alert_key}', 'dismissed')">Dismiss</button>` : ""}
          ${a.status !== "active" ? `<button class="btn btn-outline-dark btn-sm" type="button" onclick="setAlertState('${a.alert_key}', 'active')">Restore</button>` : ""}
        </td>
      </tr>`
    )
    .join("");
}

window.setAlertState = async function (alertKey, status) {
  await apiFetch("/api/alerts/state", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ alert_key: alertKey, status }),
  });
  await refreshFilteredViews();
};

async function askAssistant(questionText) {
  const history = document.getElementById("chatHistory");
  const userDiv = document.createElement("div");
  userDiv.className = "chat-msg chat-user";
  userDiv.textContent = questionText;
  history.appendChild(userDiv);

  const botDiv = document.createElement("div");
  botDiv.className = "chat-msg chat-assistant";
  botDiv.textContent = "Analyzing filtered dataset...";
  history.appendChild(botDiv);
  history.scrollTop = history.scrollHeight;

  try {
    const payload = { question: questionText, ...getFilters() };
    const res = await apiFetch("/api/assistant/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    botDiv.textContent = `[${res.mode}]\n${res.answer}`;
  } catch (err) {
    botDiv.textContent = `Error: ${err.message}`;
  }
  history.scrollTop = history.scrollHeight;
}

async function loadSupplierComparison() {
  const pid = document.getElementById("supCompareProduct").value || "ALL";
  const qty = document.getElementById("supOrderQty").value || 150;
  const res = await apiFetch(`/api/suppliers/compare?product_id=${encodeURIComponent(pid)}&order_qty=${qty}`);
  const emptyEl = document.getElementById("supplierCompareEmpty");
  const tbody = document.getElementById("supplierCompareBody");

  if (res.empty) {
    emptyEl.classList.remove("d-none");
    emptyEl.textContent = res.note;
    tbody.innerHTML = "";
    return;
  }
  emptyEl.classList.add("d-none");
  tbody.innerHTML = res.items
    .map(
      (r) => `
      <tr>
        <td class="fw-semibold">${r.product_id}</td>
        <td>${r.supplier_name}${r.notes ? `<div class="small text-muted">${r.notes}</div>` : ""}</td>
        <td class="text-end">$${r.unit_cost.toFixed(2)}</td>
        <td class="text-end">$${r.ref_avg_effective_price.toFixed(2)}</td>
        <td class="text-end">${r.est_margin_pct !== null ? r.est_margin_pct + "%" : "-"}</td>
        <td class="text-end">${r.lead_time_days}</td>
        <td class="text-end">${r.moq} ${r.moq_met ? "" : '<span class="badge bg-warning text-dark">MOQ</span>'}</td>
        <td class="text-end">${r.on_time_rate_pct}%</td>
        <td class="text-end">$${r.est_total_po_cost.toLocaleString()}</td>
        <td class="text-end"><span class="badge bg-primary">${r.score}</span></td>
        <td><button class="btn btn-outline-danger btn-sm" type="button" onclick="deleteSupplierQuote(${r.id})">&times;</button></td>
      </tr>`
    )
    .join("");
}

window.deleteSupplierQuote = async function (quoteId) {
  await apiFetch(`/api/suppliers/quotes/${quoteId}`, { method: "DELETE" });
  await Promise.all([loadSupplierComparison(), loadIntegrationsStatus()]);
};

async function loadIntegrationsStatus() {
  const data = await apiFetch("/api/integrations");
  const connectors = data.external_connectors
    .map((c) => `<li><strong>${c.name}:</strong> ${c.status}</li>`)
    .join("");
  document.getElementById("integrationsStatusBox").innerHTML = `
    <ul class="mb-0 ps-3">
      <li><strong>LLM Assistant API (<code>${data.llm_api.env_var}</code>):</strong> ${data.llm_api.status}</li>
      <li><strong>Secondary Supplier &amp; Cost Data:</strong> ${data.supplier_secondary_data.status}</li>
      <li><strong>Deep Learning LSTM:</strong> ${data.deep_learning_lstm.message || "Disabled"}</li>
      <li><strong>Local Persistence:</strong> ${data.database}</li>
      ${connectors}
    </ul>
  `;
}

function wireEvents() {
  document.getElementById("btnApplyFilters").addEventListener("click", () => refreshFilteredViews().catch((e) => showBanner(e.message)));
  document.getElementById("btnResetFilters").addEventListener("click", () => {
    const f = state.filterOptions;
    if (f) {
      document.getElementById("filterDateStart").value = f.date_min;
      document.getElementById("filterDateEnd").value = f.date_max;
      document.getElementById("filterStore").value = "ALL";
      document.getElementById("filterProduct").value = "ALL";
      document.getElementById("filterCategory").value = "ALL";
      document.getElementById("filterRegion").value = "ALL";
    }
    refreshFilteredViews().catch((e) => showBanner(e.message));
  });

  document.getElementById("toggleCsvForecast").addEventListener("change", () => {
    if (state.overviewData && !state.overviewData.empty) {
      renderOverviewTrendChart(state.overviewData.daily_trend);
    }
  });
  document.getElementById("driverSelector").addEventListener("change", renderDriverChart);
  document.getElementById("inventorySearch").addEventListener("input", renderInventoryTable);
  document.getElementById("inventoryRiskFilter").addEventListener("change", renderInventoryTable);

  document.getElementById("btnRunForecast").addEventListener("click", () => runForecast().catch((e) => showBanner(e.message)));
  document.getElementById("btnRecalculateRecs").addEventListener("click", () => refreshFilteredViews().catch((e) => showBanner(e.message)));
  document.getElementById("btnCreatePoFromRecs").addEventListener("click", () => createPoDraftFromSelected().catch((e) => showBanner(e.message)));

  document.getElementById("selectAllReorders").addEventListener("change", (ev) => {
    document.querySelectorAll(".reorder-check").forEach((c) => {
      c.checked = ev.target.checked;
    });
  });

  [["wiDiscount", "wiDiscountVal"], ["wiDemandMult", "wiDemandMultVal"], ["wiPriceDelta", "wiPriceDeltaVal"]].forEach(([inputId, lblId]) => {
    document.getElementById(inputId).addEventListener("input", (e) => {
      document.getElementById(lblId).textContent = e.target.value;
    });
  });
  document.getElementById("btnRunWhatIf").addEventListener("click", () => runWhatIf().catch((e) => showBanner(e.message)));

  document.getElementById("btnPreviewReport").addEventListener("click", () => generateReportPreview().catch((e) => showBanner(e.message)));
  document.getElementById("btnDownloadReportCsv").addEventListener("click", () => {
    const period = document.getElementById("reportPeriod").value;
    window.open(`/api/reports/generate?${toQueryString({ ...getFilters(), period, fmt: "csv" })}`, "_blank");
  });
  document.getElementById("btnDownloadReportHtml").addEventListener("click", () => {
    const period = document.getElementById("reportPeriod").value;
    window.open(`/api/reports/generate?${toQueryString({ ...getFilters(), period, fmt: "html" })}`, "_blank");
  });

  document.getElementById("assistantForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = document.getElementById("assistantInput");
    const q = input.value.trim();
    if (!q) return;
    input.value = "";
    askAssistant(q);
  });
  document.querySelectorAll(".assistant-chip").forEach((btn) => {
    btn.addEventListener("click", () => askAssistant(btn.textContent.trim()));
  });

  document.getElementById("btnSaveAlertSettings").addEventListener("click", async () => {
    try {
      await apiFetch("/api/alerts/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          low_cover_days: Number(document.getElementById("alertLowCover").value),
          excess_cover_days: Number(document.getElementById("alertExcessCover").value),
          demand_change_pct: Number(document.getElementById("alertDemandPct").value),
        }),
      });
      await refreshFilteredViews();
    } catch (e) {
      showBanner(e.message);
    }
  });
  document.getElementById("alertStatusFilter").addEventListener("change", () => {
    if (state.alertsData) renderAlerts(state.alertsData);
  });

  document.getElementById("btnConfirmUpload").addEventListener("click", async () => {
    const fileInput = document.getElementById("csvUploadInput");
    const statusEl = document.getElementById("uploadStatusMsg");
    if (!fileInput.files.length) {
      statusEl.innerHTML = `<span class="text-danger">Please choose a CSV file first.</span>`;
      return;
    }
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    statusEl.innerHTML = `<span class="text-primary">Validating schema and training models...</span>`;
    try {
      const res = await fetch("/api/dataset/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      statusEl.innerHTML = `<span class="text-success">Loaded ${data.audit.row_count.toLocaleString()} rows successfully.</span>`;
      await bootApp();
    } catch (e) {
      statusEl.innerHTML = `<span class="text-danger">${e.message}</span>`;
    }
  });

  // Resize Plotly charts cleanly when switching tabs
  document.querySelectorAll('[data-bs-toggle="pill"]').forEach((tab) => {
    tab.addEventListener("shown.bs.tab", () => {
      document.querySelectorAll(".chart-box").forEach((el) => {
        if (el.data) Plotly.Plots.resize(el);
      });
    });
  });

  document.getElementById("supplierQuoteForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await apiFetch("/api/suppliers/quotes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          product_id: document.getElementById("supProduct").value,
          supplier_name: document.getElementById("supName").value,
          unit_cost: Number(document.getElementById("supCost").value),
          lead_time_days: Number(document.getElementById("supLead").value),
          moq: Number(document.getElementById("supMoq").value),
          on_time_rate_pct: Number(document.getElementById("supOnTime").value),
          notes: document.getElementById("supNotes").value,
        }),
      });
      document.getElementById("supName").value = "";
      document.getElementById("supNotes").value = "";
      await Promise.all([loadSupplierComparison(), loadIntegrationsStatus()]);
    } catch (err) {
      showBanner(err.message);
    }
  });

  document.getElementById("btnRefreshSupplierCompare").addEventListener("click", () => {
    loadSupplierComparison().catch((e) => showBanner(e.message));
  });

  document.getElementById("btnUploadSupplierCsv").addEventListener("click", async () => {
    const fileInput = document.getElementById("supplierCsvInput");
    const msgEl = document.getElementById("supplierUploadMsg");
    if (!fileInput.files.length) {
      msgEl.innerHTML = `<span class="text-danger">Choose a supplier CSV file first.</span>`;
      return;
    }
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    try {
      const res = await fetch("/api/suppliers/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      msgEl.innerHTML = `<span class="text-success">Imported ${data.imported_count} supplier quote(s).</span>`;
      await Promise.all([loadSupplierComparison(), loadIntegrationsStatus()]);
    } catch (err) {
      msgEl.innerHTML = `<span class="text-danger">${err.message}</span>`;
    }
  });

  document.getElementById("btnLogout").addEventListener("click", async () => {
    await fetch("/api/auth/logout", { method: "POST" });
    window.location.href = "/login";
  });

  document.getElementById("btnTestLlm").addEventListener("click", async () => {
    const box = document.getElementById("llmTestResult");
    box.innerHTML = `<span class="text-muted">Testing server-side LLM configuration...</span>`;
    try {
      const res = await apiFetch("/api/integrations/test-llm", { method: "POST" });
      box.innerHTML = `<div class="alert ${res.ok ? "alert-success" : "alert-warning"} py-1 px-2 mb-0">${res.message}</div>`;
    } catch (err) {
      box.innerHTML = `<div class="alert alert-danger py-1 px-2 mb-0">${err.message}</div>`;
    }
  });

  document.getElementById("posDryRunForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const out = document.getElementById("posDryRunResult");
    try {
      const res = await apiFetch("/api/roadmap/test-pos-payload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          date: new Date().toISOString().slice(0, 10),
          store_id: document.getElementById("posStore").value.trim(),
          product_id: document.getElementById("posProd").value.trim(),
          category: "Groceries",
          region: "North",
          inventory_level: Number(document.getElementById("posInv").value),
          units_sold: Number(document.getElementById("posSold").value),
          price: Number(document.getElementById("posPrice").value),
          discount: 0,
        }),
      });
      const warnHtml = res.warnings.length ? `<div class="text-warning-emphasis mt-1">Warnings: ${res.warnings.join("; ")}</div>` : "";
      out.innerHTML = `<div class="alert alert-info py-1 px-2 mb-0"><strong>Dry-Run Valid:</strong> ${res.message}${warnHtml}</div>`;
    } catch (err) {
      out.innerHTML = `<div class="alert alert-danger py-1 px-2 mb-0">${err.message}</div>`;
    }
  });
}

async function bootApp() {
  try {
    await loadInitialMeta();
    await Promise.all([
      refreshFilteredViews(),
      loadModelMetrics(),
      runForecast(),
      runWhatIf(),
      generateReportPreview(),
      loadPoDrafts(),
      loadSupplierComparison(),
      loadIntegrationsStatus(),
    ]);
  } catch (err) {
    showBanner(`Startup / Load Error: ${err.message}`);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  wireEvents();
  bootApp();
});
