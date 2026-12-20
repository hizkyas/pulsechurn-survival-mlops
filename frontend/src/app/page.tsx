"use client";

import { useCallback, useEffect, useState } from "react";
import { Activity, BarChart3, BrainCircuit, DollarSign, Loader2, RefreshCw, TrendingUp, Users } from "lucide-react";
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
import { api, type CustomerRow, type CustomerShap, type ModelCard, type RoiSimulation } from "@/lib/api";

type Tab = "uplift" | "survival" | "calibration" | "customers";

function segBadge(seg: string) {
  switch (seg) {
    case "Persuadable":
      return "bg-emerald-50 text-emerald-700 ring-emerald-200";
    case "Sure Thing":
      return "bg-sky-50 text-sky-700 ring-sky-200";
    case "Lost Cause":
      return "bg-amber-50 text-amber-800 ring-amber-200";
    default:
      return "bg-rose-50 text-rose-700 ring-rose-200";
  }
}

export default function PulseChurnStudio() {
  const [tab, setTab] = useState<Tab>("uplift");
  const [card, setCard] = useState<ModelCard | null>(null);
  const [customers, setCustomers] = useState<CustomerRow[]>([]);
  const [selectedIdx, setSelectedIdx] = useState<number>(0);
  const [shap, setShap] = useState<CustomerShap | null>(null);
  const [budget, setBudget] = useState(15000);
  const [offerCost, setOfferCost] = useState(45);
  const [roi, setRoi] = useState<RoiSimulation | null>(null);
  const [loading, setLoading] = useState(true);
  const [retraining, setRetraining] = useState(false);

  const loadAll = useCallback(async () => {
    const [mc, custs, r] = await Promise.all([
      api.getModelCard(),
      api.getCustomers(),
      api.simulateRoi(15000, 45),
    ]);
    setCard(mc);
    setCustomers(custs);
    setRoi(r);
    if (custs.length > 0) setShap(await api.explainCustomer(0));
  }, []);

  useEffect(() => {
    loadAll().finally(() => setLoading(false));
  }, [loadAll]);

  useEffect(() => {
    const t = setTimeout(() => {
      api.simulateRoi(budget, offerCost).then(setRoi).catch(() => {});
    }, 180);
    return () => clearTimeout(t);
  }, [budget, offerCost]);

  async function selectCustomer(idx: number) {
    setSelectedIdx(idx);
    setShap(await api.explainCustomer(idx));
  }

  async function handleRetrain() {
    setRetraining(true);
    try {
      const updated = await api.retrain();
      setCard(updated);
      setRoi(await api.simulateRoi(budget, offerCost));
    } finally {
      setRetraining(false);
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
    { key: "uplift", label: "Causal Uplift & ROI", icon: DollarSign },
    { key: "survival", label: "Survival Analysis (KM)", icon: Activity },
    { key: "calibration", label: "Calibration & Benchmarks", icon: BarChart3 },
    { key: "customers", label: "Customer SHAP Explorer", icon: Users },
  ];

  // Merge annual & monthly KM curves by index for clean side-by-side chart
  const kmData = card.survival_analysis.curves.overall.map((pt, i) => ({
    month: pt.month,
    Overall: pt.survival_prob,
    Annual: card.survival_analysis.curves.annual_contract[i]?.survival_prob ?? null,
    Monthly: card.survival_analysis.curves.monthly_contract[i]?.survival_prob ?? null,
  }));

  const segData = Object.entries(card.causal_uplift.segment_counts).map(([name, count]) => ({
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
                Survival Analysis · Probability Calibration · Causal Uplift ({card.model_version})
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
            <p className="text-[11px] text-slate-500">Raw Brier: {card.churn_classifier.raw_brier}</p>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <p className="text-xs text-slate-500">Survival C-Index</p>
            <p className="mt-1 text-2xl font-bold tabular-nums text-teal-700">
              {card.survival_analysis.concordance_index}
            </p>
            <p className="text-[11px] text-slate-500">Cohort n={card.cohort_size.toLocaleString()}</p>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <p className="text-xs text-slate-500">Causal Uplift AUUC</p>
            <p className="mt-1 text-2xl font-bold tabular-nums text-emerald-700">
              {card.causal_uplift.x_learner_auuc}
            </p>
            <p className="text-[11px] text-slate-500">
              {card.causal_uplift.selected_model} · ATE -{card.causal_uplift.overall_ate_pct}% churn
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
          {tab === "uplift" && (
            <div className="space-y-6">
              <div className="grid gap-6 lg:grid-cols-3">
                <div className="space-y-4 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                  <h2 className="text-sm font-semibold text-slate-900">Retention Budget Simulator</h2>
                  <div>
                    <div className="mb-1 flex justify-between text-xs">
                      <span className="text-slate-600">Campaign Budget</span>
                      <span className="tabular-nums font-bold text-indigo-700">${budget.toLocaleString()}</span>
                    </div>
                    <input
                      type="range"
                      min={2000}
                      max={60000}
                      step={1000}
                      value={budget}
                      onChange={(e) => setBudget(Number(e.target.value))}
                      className="w-full accent-indigo-600"
                    />
                  </div>
                  <div>
                    <div className="mb-1 flex justify-between text-xs">
                      <span className="text-slate-600">Offer Cost / Customer</span>
                      <span className="tabular-nums font-bold text-indigo-700">${offerCost}</span>
                    </div>
                    <input
                      type="range"
                      min={15}
                      max={150}
                      step={5}
                      value={offerCost}
                      onChange={(e) => setOfferCost(Number(e.target.value))}
                      className="w-full accent-indigo-600"
                    />
                  </div>
                  {roi && (
                    <div className="space-y-2.5 border-t border-slate-100 pt-3 text-xs tabular-nums">
                      <div className="rounded-xl bg-emerald-50 p-3">
                        <p className="font-semibold text-emerald-800">Causal Uplift Targeting</p>
                        <p className="mt-1 text-lg font-bold text-emerald-700">
                          +${roi.uplift_strategy.net_roi_dollars.toLocaleString()} Net ROI
                        </p>
                        <p className="text-[11px] text-emerald-700">
                          ~{roi.uplift_strategy.expected_customers_saved} customers saved
                        </p>
                      </div>
                      <div className="rounded-xl bg-slate-100 p-3">
                        <p className="font-semibold text-slate-700">Naive High-Churn Targeting</p>
                        <p className="mt-1 text-base font-bold text-slate-800">
                          +${roi.naive_high_churn_strategy.net_roi_dollars.toLocaleString()} Net ROI
                        </p>
                      </div>
                      <p className="font-semibold text-indigo-700">
                        Incremental Lift vs. Naive: +${roi.incremental_lift_dollars.toLocaleString()}
                      </p>
                    </div>
                  )}
                </div>

                <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm lg:col-span-2">
                  <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-900">
                    <TrendingUp className="h-4 w-4 text-indigo-600" />
                    Qini Uplift Curve (Out-of-Fold Causal Targeting vs. Random)
                  </h2>
                  <div className="h-72 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={card.causal_uplift.qini_curve}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="pct_targeted" tickFormatter={(v) => `${v}%`} tick={{ fontSize: 11 }} />
                        <YAxis tickFormatter={(v) => `${v}%`} tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Legend />
                        <Line type="monotone" dataKey="model_uplift" name="X-Learner Uplift" stroke="#4f46e5" strokeWidth={2.5} />
                        <Line type="monotone" dataKey="random_uplift" name="Random Targeting" stroke="#94a3b8" strokeDasharray="4 4" />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <h2 className="mb-3 text-sm font-semibold text-slate-900">Causal Quadrant Segmentation</h2>
                <div className="h-52 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={segData}>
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
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    Kaplan-Meier Survival Curves S(t) by Contract Type
                  </h2>
                  <p className="text-xs text-slate-500">
                    Concordance Index: <strong>{card.survival_analysis.concordance_index}</strong> · Median survival (Monthly):{" "}
                    <strong>{card.survival_analysis.median_survival_months.monthly_contract ?? ">36"} mo</strong>
                  </p>
                </div>
              </div>
              <div className="h-80 w-full">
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
          )}

          {tab === "calibration" && (
            <div className="grid gap-6 lg:grid-cols-2">
              <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <h2 className="mb-3 text-sm font-semibold text-slate-900">
                  Probability Calibration Curve (Predicted vs. Observed)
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
                      <Line type="monotone" dataKey="predicted" name="Perfect Calibration" stroke="#94a3b8" strokeDasharray="4 4" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                <h2 className="mb-3 text-sm font-semibold text-slate-900">5-Fold Stratified CV Model Comparison</h2>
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
              </div>
            </div>
          )}

          {tab === "customers" && (
            <div className="grid gap-6 lg:grid-cols-3">
              <div className="overflow-x-auto rounded-2xl border border-slate-200 bg-white shadow-sm lg:col-span-2">
                <table className="min-w-full divide-y divide-slate-200 text-xs tabular-nums">
                  <thead className="bg-slate-50 text-left uppercase text-slate-500">
                    <tr>
                      <th className="px-4 py-3">Customer</th>
                      <th className="px-4 py-3">Segment</th>
                      <th className="px-4 py-3">Churn P</th>
                      <th className="px-4 py-3">Uplift (CATE)</th>
                      <th className="px-4 py-3">Annual Value</th>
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
                          <span className="ml-1.5 text-[10px] font-normal text-slate-500">{c.contract}</span>
                        </td>
                        <td className="px-4 py-2.5">
                          <span className={`rounded-md px-2 py-0.5 text-[10px] font-bold ring-1 ring-inset ${segBadge(c.segment)}`}>
                            {c.segment}
                          </span>
                        </td>
                        <td className="px-4 py-2.5">{(c.churn_prob * 100).toFixed(1)}%</td>
                        <td className="px-4 py-2.5 font-semibold text-emerald-700">
                          {c.uplift_cate >= 0 ? "+" : ""}
                          {(c.uplift_cate * 100).toFixed(1)}%
                        </td>
                        <td className="px-4 py-2.5">${c.annual_value.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {shap && (
                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                  <h3 className="text-sm font-bold text-slate-900">{shap.customer_id} — SHAP Drivers</h3>
                  <p className="mt-1 text-xs text-slate-500">
                    Base {(shap.base_churn_prob * 100).toFixed(1)}% → Predicted{" "}
                    <strong>{(shap.predicted_churn_prob * 100).toFixed(1)}%</strong> ({shap.segment})
                  </p>
                  <div className="mt-4 space-y-2 text-xs">
                    {shap.contributions.map((it) => (
                      <div key={it.feature} className="flex items-center justify-between border-b border-slate-100 pb-1.5">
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
              )}
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
