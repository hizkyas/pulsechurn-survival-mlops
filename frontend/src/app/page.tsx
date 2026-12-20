"use client";

import { ChangeEvent, useCallback, useEffect, useState } from "react";
import { Activity, BarChart3, BrainCircuit, DollarSign, FileSpreadsheet, Loader2, RefreshCw, Users } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, type BatchScoreResponse, type CustomerRow, type CustomerShap, type ModelCard, type ThresholdSim } from "@/lib/api";

type Tab = "revenue" | "survival" | "calibration" | "customers" | "batch";

function tierBadge(tier: string) {
  switch (tier) {
    case "Critical":
      return "bg-rose-50 text-rose-700 ring-rose-200";
    case "High":
      return "bg-amber-50 text-amber-800 ring-amber-200";
    case "Moderate":
      return "bg-sky-50 text-sky-700 ring-sky-200";
    default:
      return "bg-emerald-50 text-emerald-700 ring-emerald-200";
  }
}

export default function PulseChurnStudio() {
  const [tab, setTab] = useState<Tab>("revenue");
  const [card, setCard] = useState<ModelCard | null>(null);
  const [customers, setCustomers] = useState<CustomerRow[]>([]);
  const [selectedIdx, setSelectedIdx] = useState<number>(0);
  const [shap, setShap] = useState<CustomerShap | null>(null);

  const [threshold, setThreshold] = useState(0.40);
  const [saveRate, setSaveRate] = useState(0.35);
  const [sim, setSim] = useState<ThresholdSim | null>(null);

  const [batch, setBatch] = useState<BatchScoreResponse | null>(null);
  const [batchLoading, setBatchLoading] = useState(false);

  const [loading, setLoading] = useState(true);
  const [retraining, setRetraining] = useState(false);

  // What-If simulator + Champion/Challenger + Batch history state
  const [whatIfUsageDrop, setWhatIfUsageDrop] = useState(42);
  const [whatIfNps, setWhatIfNps] = useState(5.5);
  const [whatIfAnnual, setWhatIfAnnual] = useState(false);
  const [whatIfPred, setWhatIfPred] = useState<Awaited<ReturnType<typeof api.predictWhatIf>> | null>(null);
  const [challengerRes, setChallengerRes] = useState<Awaited<ReturnType<typeof api.runChallengerGate>> | null>(null);
  const [chalLoading, setChalLoading] = useState(false);
  const [batchHistory, setBatchHistory] = useState<Awaited<ReturnType<typeof api.listHistory>>>([]);

  const loadAll = useCallback(async () => {
    const [mc, custs, th, hist] = await Promise.all([
      api.getModelCard(),
      api.getCustomers(),
      api.simulateThreshold(0.40, 0.35, 45),
      api.listHistory(),
    ]);
    setCard(mc);
    setCustomers(custs);
    setSim(th);
    setBatchHistory(hist);
    if (custs.length > 0) setShap(await api.explainCustomer(0));
  }, []);

  useEffect(() => {
    loadAll().finally(() => setLoading(false));
  }, [loadAll]);

  useEffect(() => {
    const t = setTimeout(() => {
      api.simulateThreshold(threshold, saveRate, 45).then(setSim).catch(() => {});
    }, 180);
    return () => clearTimeout(t);
  }, [threshold, saveRate]);

  useEffect(() => {
    const t = setTimeout(() => {
      api
        .predictWhatIf({
          tenure_months: 6,
          monthly_spend: 180,
          usage_drop_pct: whatIfUsageDrop,
          support_tickets_30d: 3,
          nps_score: whatIfNps,
          seats_active: 5,
          is_annual_contract: whatIfAnnual,
          auto_renew: whatIfAnnual,
        })
        .then(setWhatIfPred)
        .catch(() => {});
    }, 180);
    return () => clearTimeout(t);
  }, [whatIfUsageDrop, whatIfNps, whatIfAnnual]);

  async function selectCustomer(idx: number) {
    setSelectedIdx(idx);
    setShap(await api.explainCustomer(idx));
  }

  async function handleRetrain() {
    setRetraining(true);
    try {
      const updated = await api.retrain();
      setCard(updated);
      setSim(await api.simulateThreshold(threshold, saveRate, 45));
    } finally {
      setRetraining(false);
    }
  }

  async function runSampleBatch() {
    const csvText = [
      "tenure_months,monthly_spend,usage_drop_pct,support_tickets_30d,nps_score,seats_active,is_annual_contract,auto_renew",
      "3,220,62,4,4.2,5,0,0",
      "28,480,8,0,8.9,14,1,1",
      "6,145,45,3,5.5,4,0,1",
      "19,310,18,1,7.6,8,1,1",
      "2,95,78,6,2.8,2,0,0",
    ].join("\n");
    const file = new File([csvText], "sample_cohort.csv", { type: "text/csv" });
    setBatchLoading(true);
    try {
      setBatch(await api.batchScore(file));
      setBatchHistory(await api.listHistory());
    } finally {
      setBatchLoading(false);
    }
  }

  async function handleChallenger() {
    setChalLoading(true);
    try {
      setChallengerRes(await api.runChallengerGate());
    } finally {
      setChalLoading(false);
    }
  }

  async function onBatchUpload(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0];
    if (!f) return;
    setBatchLoading(true);
    try {
      setBatch(await api.batchScore(f));
    } finally {
      setBatchLoading(false);
      e.target.value = "";
    }
  }

  if (loading || !card) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-50 text-slate-600">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-indigo-600" /> Loading PulseChurn ML Studio...
      </div>
    );
  }

  const tabs: { key: Tab; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
    { key: "revenue", label: "ARR & Threshold Optimizer", icon: DollarSign },
    { key: "survival", label: "Survival & Hazard Ratios", icon: Activity },
    { key: "calibration", label: "Calibration & Benchmarks", icon: BarChart3 },
    { key: "customers", label: "Customer SHAP & Conformal", icon: Users },
    { key: "batch", label: "Batch CSV & KS Drift", icon: FileSpreadsheet },
  ];

  const kmData = card.survival_analysis.curves.overall.map((pt, i) => ({
    month: pt.month,
    Overall: pt.survival_prob,
    Annual: card.survival_analysis.curves.annual_contract[i]?.survival_prob ?? null,
    Monthly: card.survival_analysis.curves.monthly_contract[i]?.survival_prob ?? null,
  }));

  const tierData = Object.entries(card.segmentation.risk_tier_counts).map(([name, count]) => ({
    name,
    count,
  }));

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
          <div className="flex items-center gap-2.5">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white">
              <BrainCircuit className="h-5 w-5" />
            </span>
            <div>
              <h1 className="text-base font-bold text-slate-900">PulseChurn Studio</h1>
              <p className="text-[11px] text-slate-500">
                Survival Analysis · Hazard Ratios · Isotonic Calibration · Conformal CI ({card.model_version})
              </p>
            </div>
          </div>
          <button
            onClick={handleRetrain}
            disabled={retraining}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-60"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${retraining ? "animate-spin" : ""}`} />
            {retraining ? "Retraining..." : "Retrain Cohort"}
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        {/* KPIs */}
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <p className="text-xs text-slate-500">Calibrated ROC-AUC</p>
            <p className="mt-1 text-2xl font-bold tabular-nums text-indigo-700">
              {card.churn_classifier.cv_roc_auc}
            </p>
            <p className="text-[11px] text-slate-500">
              {card.churn_classifier.selected_model} · PR-AUC {card.churn_classifier.cv_pr_auc}
            </p>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <p className="text-xs text-slate-500">Brier Score (Isotonic)</p>
            <p className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
              {card.churn_classifier.calibrated_brier}
            </p>
            <p className="text-[11px] text-slate-500">90% Conformal Band: ±{(card.conformal_margin_90 * 100).toFixed(1)}%</p>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <p className="text-xs text-slate-500">Survival C-Index</p>
            <p className="mt-1 text-2xl font-bold tabular-nums text-teal-700">
              {card.survival_analysis.concordance_index}
            </p>
            <p className="text-[11px] text-slate-500">KMeans Silhouette (k=4): {card.segmentation.silhouette_score}</p>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <p className="text-xs text-slate-500">Expected ARR at Risk</p>
            <p className="mt-1 text-2xl font-bold tabular-nums text-rose-600">
              ${Math.round(card.expected_arr_at_risk).toLocaleString()}
            </p>
            <p className="text-[11px] text-slate-500">
              of ${Math.round(card.total_cohort_arr).toLocaleString()} cohort ARR
            </p>
          </div>
        </div>

        {/* Tabs */}
        <div className="mt-6 flex flex-wrap gap-2 border-b border-slate-200 pb-2">
          {tabs.map(({ key, label, icon: Icon }) => (
            <button
              key={key}
              onClick={() => setTab(key)}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
                tab === key ? "bg-slate-900 text-white" : "text-slate-600 hover:bg-slate-200/70"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          ))}
        </div>

        <div className="mt-6">
          {tab === "revenue" && (
            <div className="grid gap-6 lg:grid-cols-3">
              <div className="space-y-4 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <h2 className="text-sm font-semibold text-slate-900">Cost-Weighted Threshold Optimizer</h2>
                <div>
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="text-slate-600">Churn Alert Threshold</span>
                    <span className="tabular-nums font-bold text-indigo-700">{(threshold * 100).toFixed(0)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0.15}
                    max={0.85}
                    step={0.05}
                    value={threshold}
                    onChange={(e) => setThreshold(Number(e.target.value))}
                    className="w-full accent-indigo-600"
                  />
                </div>
                <div>
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="text-slate-600">CS Save-Rate Assumption</span>
                    <span className="tabular-nums font-bold text-indigo-700">{(saveRate * 100).toFixed(0)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={0.7}
                    step={0.05}
                    value={saveRate}
                    onChange={(e) => setSaveRate(Number(e.target.value))}
                    className="w-full accent-indigo-600"
                  />
                </div>
                {sim && (
                  <div className="space-y-2 border-t border-slate-100 pt-3 text-xs tabular-nums">
                    <div className="rounded-xl bg-indigo-50 p-3">
                      <p className="font-semibold text-indigo-900">Net ARR Protected</p>
                      <p className="mt-1 text-xl font-bold text-indigo-700">
                        +${Math.round(sim.net_arr_impact).toLocaleString()}
                      </p>
                      <p className="text-[11px] text-indigo-700">
                        {sim.accounts_flagged} accounts ({sim.pct_cohort_flagged}%) · Cost ${sim.outreach_cost_total.toLocaleString()}
                      </p>
                    </div>
                  </div>
                )}
              </div>

              <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm lg:col-span-2">
                <h2 className="mb-3 text-sm font-semibold text-slate-900">Cohort Risk Tier Distribution</h2>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={tierData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="count" fill="#4f46e5" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {tab === "survival" && (
            <div className="space-y-6">
              <div className="grid gap-6 lg:grid-cols-3">
                <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm lg:col-span-2">
                  <h2 className="mb-1 text-sm font-semibold text-slate-900">
                    Kaplan-Meier Survival Curves S(t) by Contract Type
                  </h2>
                  <p className="mb-4 text-xs text-slate-500">
                    C-Index: <strong>{card.survival_analysis.concordance_index}</strong> · Median survival (Monthly):{" "}
                    <strong>{card.survival_analysis.median_survival_months.monthly_contract ?? ">36"} mo</strong>
                  </p>
                  <div className="h-72 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={kmData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="month" tickFormatter={(v) => `M${v}`} tick={{ fontSize: 11 }} />
                        <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Legend />
                        <Line type="stepAfter" dataKey="Annual" stroke="#0d9488" strokeWidth={2.5} dot={false} />
                        <Line type="stepAfter" dataKey="Overall" stroke="#4f46e5" strokeWidth={2} dot={false} />
                        <Line type="stepAfter" dataKey="Monthly" stroke="#e11d48" strokeWidth={2.5} dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                  <h2 className="mb-3 text-sm font-semibold text-slate-900">Standardized Hazard Ratios exp(β)</h2>
                  <div className="space-y-2 text-xs">
                    {card.survival_analysis.hazard_ratios.map((h) => (
                      <div key={h.feature} className="flex items-center justify-between border-b border-slate-100 pb-1.5">
                        <span className="font-mono text-[11px] text-slate-700">{h.feature}</span>
                        <span
                          className={`tabular-nums font-bold ${
                            h.direction === "increases_risk" ? "text-rose-600" : "text-emerald-700"
                          }`}
                        >
                          {h.hazard_ratio}×
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {card.survival_analysis.cohort_heatmap && (
                <div className="overflow-x-auto rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                  <h2 className="mb-3 text-sm font-semibold text-slate-900">
                    Cohort Retention Heatmap (Tenure Cohort × Horizon %)
                  </h2>
                  <table className="min-w-full border-collapse text-xs tabular-nums">
                    <thead>
                      <tr className="text-left text-slate-500">
                        <th className="py-2 pr-4">Cohort</th>
                        <th className="py-2 pr-4">Accounts</th>
                        <th className="px-3 py-2 text-center">M1</th>
                        <th className="px-3 py-2 text-center">M3</th>
                        <th className="px-3 py-2 text-center">M6</th>
                        <th className="px-3 py-2 text-center">M9</th>
                        <th className="px-3 py-2 text-center">M12</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {card.survival_analysis.cohort_heatmap.map((row) => (
                        <tr key={row.cohort}>
                          <td className="py-2 pr-4 font-semibold text-slate-800">{row.cohort}</td>
                          <td className="py-2 pr-4 text-slate-500">{row.size}</td>
                          {[row.m1, row.m3, row.m6, row.m9, row.m12].map((val, idx) => (
                            <td
                              key={idx}
                              style={{ backgroundColor: `rgba(79, 70, 229, ${Math.max(0.08, val / 120)})` }}
                              className={`border border-white px-3 py-2 text-center font-semibold ${
                                val >= 75 ? "text-white" : "text-slate-900"
                              }`}
                            >
                              {val}%
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {tab === "calibration" && (
            <div className="grid gap-6 lg:grid-cols-2">
              <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <h2 className="mb-3 text-sm font-semibold text-slate-900">
                  Isotonic Calibration Curve (Predicted vs. Observed)
                </h2>
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={card.churn_classifier.calibration_curve}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="predicted" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Line type="monotone" dataKey="observed" name="Calibrated Model" stroke="#4f46e5" strokeWidth={2.5} />
                      <Line type="monotone" dataKey="predicted" name="Ideal Diagonal" stroke="#94a3b8" strokeDasharray="4 4" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="space-y-4 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <h2 className="text-sm font-semibold text-slate-900">5-Fold Stratified CV Benchmarks</h2>
                <table className="min-w-full divide-y divide-slate-200 text-xs tabular-nums">
                  <thead>
                    <tr className="text-left text-slate-500">
                      <th className="py-2">Model</th>
                      <th className="py-2">ROC-AUC</th>
                      <th className="py-2">PR-AUC</th>
                      <th className="py-2">Brier</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {card.churn_classifier.model_comparison.map((m) => (
                      <tr key={m.model} className={m.model === card.churn_classifier.selected_model ? "bg-indigo-50/70 font-semibold" : ""}>
                        <td className="py-2.5 font-mono">{m.model}</td>
                        <td className="py-2.5">{m.cv_roc_auc}</td>
                        <td className="py-2.5">{m.cv_pr_auc}</td>
                        <td className="py-2.5">{m.brier_score}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>

                <div className="border-t border-slate-100 pt-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-800">Champion vs. Challenger Gate</span>
                    <button
                      onClick={handleChallenger}
                      disabled={chalLoading}
                      className="rounded-lg bg-slate-900 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-indigo-700"
                    >
                      {chalLoading ? "Evaluating..." : "Run Challenger Gate"}
                    </button>
                  </div>
                  {challengerRes && (
                    <div className="mt-2 rounded-xl bg-slate-50 p-3 text-[11px] tabular-nums">
                      <span
                        className={`rounded px-1.5 py-0.5 font-bold ${
                          challengerRes.promoted ? "bg-emerald-100 text-emerald-800" : "bg-rose-100 text-rose-800"
                        }`}
                      >
                        {challengerRes.decision}
                      </span>
                      <p className="mt-1 text-slate-600">
                        Challenger ROC-AUC: {challengerRes.challenger.cv_roc_auc} (Δ {challengerRes.deltas.roc_auc_delta >= 0 ? "+" : ""}{challengerRes.deltas.roc_auc_delta}) · Brier Δ {challengerRes.deltas.brier_delta}
                      </p>
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {tab === "customers" && (
            <div className="grid gap-6 lg:grid-cols-3">
              <div className="overflow-x-auto rounded-2xl border border-slate-200 bg-white shadow-sm lg:col-span-2">
                <table className="min-w-full divide-y divide-slate-200 text-xs tabular-nums">
                  <thead className="bg-slate-50 text-left uppercase text-slate-500">
                    <tr>
                      <th className="px-4 py-3">Account</th>
                      <th className="px-4 py-3">Risk Tier</th>
                      <th className="px-4 py-3">Churn P (90% CI)</th>
                      <th className="px-4 py-3">ARR at Risk</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {customers.slice(0, 25).map((c, idx) => (
                      <tr
                        key={c.customer_id}
                        onClick={() => selectCustomer(idx)}
                        className={`cursor-pointer hover:bg-indigo-50/40 ${selectedIdx === idx ? "bg-indigo-50" : ""}`}
                      >
                        <td className="px-4 py-2.5 font-semibold text-slate-900">
                          {c.customer_id}
                          <span className="ml-1.5 text-[10px] font-normal text-slate-500">
                            {c.contract} · C{c.cluster_id}
                          </span>
                        </td>
                        <td className="px-4 py-2.5">
                          <span className={`rounded-md px-2 py-0.5 text-[10px] font-bold ring-1 ring-inset ${tierBadge(c.risk_tier)}`}>
                            {c.risk_tier}
                          </span>
                        </td>
                        <td className="px-4 py-2.5">
                          <strong>{(c.churn_prob * 100).toFixed(1)}%</strong>{" "}
                          <span className="text-[10px] text-slate-500">
                            [{(c.ci_low * 100).toFixed(0)}–{(c.ci_high * 100).toFixed(0)}%]
                          </span>
                        </td>
                        <td className="px-4 py-2.5 font-semibold text-rose-600">${c.arr_at_risk.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {shap && (
                <div className="space-y-4">
                  <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                    <h3 className="text-sm font-bold text-slate-900">{shap.customer_id} — SHAP & 24-Mo Survival</h3>
                    <p className="mt-1 text-xs text-slate-500">
                      Base {(shap.base_churn_prob * 100).toFixed(1)}% →{" "}
                      <strong>{(shap.predicted_churn_prob * 100).toFixed(1)}%</strong> ({shap.risk_tier})
                    </p>
                    {shap.individual_survival && (
                      <div className="mt-3 h-36 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={shap.individual_survival.curve}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                            <XAxis dataKey="month" tick={{ fontSize: 10 }} />
                            <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tick={{ fontSize: 10 }} />
                            <Tooltip />
                            <Line type="monotone" dataKey="survival_prob" stroke="#4f46e5" strokeWidth={2} dot={false} />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    )}
                    <div className="mt-3 space-y-1.5 text-xs">
                      {shap.contributions.slice(0, 6).map((it) => (
                        <div key={it.feature} className="flex items-center justify-between border-b border-slate-100 pb-1">
                          <span className="text-slate-600">
                            {it.feature} <span className="text-[10px] text-slate-400">({it.value})</span>
                          </span>
                          <span className={`tabular-nums font-semibold ${it.shap_contribution >= 0 ? "text-rose-600" : "text-emerald-700"}`}>
                            {it.shap_contribution >= 0 ? "+" : ""}
                            {(it.shap_contribution * 100).toFixed(1)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="space-y-3 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm text-xs">
                    <h3 className="text-sm font-bold text-slate-900">Live What-If Simulator</h3>
                    <div>
                      <div className="flex justify-between">
                        <span>Usage Drop</span>
                        <span className="font-semibold text-indigo-700">{whatIfUsageDrop}%</span>
                      </div>
                      <input type="range" min={0} max={90} value={whatIfUsageDrop} onChange={(e) => setWhatIfUsageDrop(Number(e.target.value))} className="w-full accent-indigo-600" />
                    </div>
                    <div>
                      <div className="flex justify-between">
                        <span>NPS Score</span>
                        <span className="font-semibold text-indigo-700">{whatIfNps}</span>
                      </div>
                      <input type="range" min={0} max={10} step={0.5} value={whatIfNps} onChange={(e) => setWhatIfNps(Number(e.target.value))} className="w-full accent-indigo-600" />
                    </div>
                    <label className="flex items-center gap-2">
                      <input type="checkbox" checked={whatIfAnnual} onChange={(e) => setWhatIfAnnual(e.target.checked)} className="accent-indigo-600" />
                      Annual Contract + Auto-Renew
                    </label>
                    {whatIfPred && (
                      <div className="rounded-xl bg-indigo-50 p-3 tabular-nums">
                        <p className="font-bold text-indigo-900">
                          Churn {(whatIfPred.churn_probability * 100).toFixed(1)}% ({whatIfPred.risk_tier})
                        </p>
                        <p className="text-[11px] text-indigo-700">
                          90% CI [{(whatIfPred.ci_low * 100).toFixed(0)}–{(whatIfPred.ci_high * 100).toFixed(0)}%] · 12m Survival {(whatIfPred.individual_survival.survival_12m * 100).toFixed(1)}%
                        </p>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {batchHistory.length > 0 && (
                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm text-xs">
                  <h3 className="mb-3 text-sm font-semibold text-slate-900">Persisted Batch Audit History</h3>
                  <div className="space-y-2 tabular-nums">
                    {batchHistory.slice(0, 5).map((h) => (
                      <div key={h.id} className="flex items-center justify-between rounded-lg border border-slate-100 px-3 py-2">
                        <span className="font-mono">{h.filename} ({h.scored_count} rows)</span>
                        <span className="text-slate-600">
                          ARR at Risk ${h.total_arr_at_risk.toLocaleString()} · Drift {h.drift_features_count} · Critical {h.critical_accounts_count}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {tab === "batch" && (
            <div className="space-y-6">
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">Batch CSV Scoring & Kolmogorov-Smirnov Drift</h2>
                  <p className="text-xs text-slate-500">
                    Score a customer CSV and run 2-sample KS distribution drift tests against the training baseline.
                  </p>
                </div>
                <div className="flex gap-2">
                  <button
                    onClick={runSampleBatch}
                    disabled={batchLoading}
                    className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                  >
                    Score Sample CSV (5 Rows)
                  </button>
                  <label className="cursor-pointer rounded-xl border border-slate-300 px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50">
                    Upload CSV
                    <input type="file" accept=".csv" className="hidden" onChange={onBatchUpload} />
                  </label>
                </div>
              </div>

              {batch && (
                <div className="grid gap-6 lg:grid-cols-2">
                  <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm text-xs">
                    <h3 className="mb-3 text-sm font-semibold text-slate-900">
                      Scored Accounts ({batch.scored_count}) · ARR at Risk ${batch.total_arr_at_risk.toLocaleString()}
                    </h3>
                    <div className="space-y-2 tabular-nums">
                      {batch.predictions.map((p) => (
                        <div key={p.row_index} className="flex items-center justify-between rounded-lg border border-slate-100 px-3 py-2">
                          <span>Row #{p.row_index + 1} · C{p.cluster_id}</span>
                          <span className={`rounded px-2 py-0.5 text-[10px] font-bold ring-1 ring-inset ${tierBadge(p.risk_tier)}`}>
                            {p.risk_tier} ({(p.churn_prob * 100).toFixed(1)}%)
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm text-xs">
                    <h3 className="mb-3 text-sm font-semibold text-slate-900">2-Sample KS Drift Report</h3>
                    <table className="min-w-full divide-y divide-slate-200 tabular-nums">
                      <thead>
                        <tr className="text-left text-slate-500">
                          <th className="py-1.5">Feature</th>
                          <th className="py-1.5">KS Stat</th>
                          <th className="py-1.5">p-value</th>
                          <th className="py-1.5">Status</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {batch.drift_report.map((d) => (
                          <tr key={d.feature}>
                            <td className="py-1.5 font-mono text-[11px]">{d.feature}</td>
                            <td className="py-1.5">{d.ks_stat}</td>
                            <td className="py-1.5">{d.p_value}</td>
                            <td className="py-1.5">
                              <span className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${d.drift_detected ? "bg-rose-50 text-rose-700" : "bg-emerald-50 text-emerald-700"}`}>
                                {d.drift_detected ? "DRIFT" : "OK"}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {batchHistory.length > 0 && (
                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm text-xs">
                  <h3 className="mb-3 text-sm font-semibold text-slate-900">Persisted Batch Audit History</h3>
                  <div className="space-y-2 tabular-nums">
                    {batchHistory.slice(0, 5).map((h) => (
                      <div key={h.id} className="flex items-center justify-between rounded-lg border border-slate-100 px-3 py-2">
                        <span className="font-mono">{h.filename} ({h.scored_count} rows)</span>
                        <span className="text-slate-600">
                          ARR at Risk ${h.total_arr_at_risk.toLocaleString()} · Drift {h.drift_features_count} · Critical {h.critical_accounts_count}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
