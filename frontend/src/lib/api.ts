const API_BASE = process.env.NEXT_PUBLIC_API_URL || "";

async function req<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers || {});
  if (!(options.body instanceof FormData) && options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const res = await fetch(`${API_BASE}${path}`, { ...options, headers, cache: "no-store" });
  if (!res.ok) throw new Error(`API error (${res.status})`);
  return res.json() as Promise<T>;
}

export interface SurvivalPoint {
  month: number;
  survival_prob: number;
  at_risk: number;
}

export interface ModelCard {
  model_version: string;
  artifact_sha256: string;
  cohort_size: number;
  churn_rate_pct: number;
  total_cohort_arr: number;
  expected_arr_at_risk: number;
  conformal_margin_90: number;
  churn_classifier: {
    selected_model: string;
    calibration_method: string;
    cv_roc_auc: number;
    cv_pr_auc: number;
    raw_brier: number;
    calibrated_brier: number;
    model_comparison: { model: string; cv_roc_auc: number; cv_pr_auc: number; brier_score: number }[];
    calibration_curve: { predicted: number; observed: number }[];
  };
  survival_analysis: {
    concordance_index: number;
    median_survival_months: { monthly_contract: number | null; annual_contract: number | null };
    hazard_ratios: { feature: string; hazard_ratio: number; direction: string }[];
    cohort_heatmap: { cohort: string; size: number; m1: number; m3: number; m6: number; m9: number; m12: number }[];
    curves: {
      overall: SurvivalPoint[];
      annual_contract: SurvivalPoint[];
      monthly_contract: SurvivalPoint[];
      high_risk: SurvivalPoint[];
      low_risk: SurvivalPoint[];
    };
  };
  segmentation: {
    kmeans_k: number;
    silhouette_score: number;
    risk_tier_counts: Record<string, number>;
  };
}

export interface CustomerRow {
  customer_id: string;
  tenure_months: number;
  monthly_spend: number;
  usage_drop_pct: number;
  support_tickets_30d: number;
  nps_score: number;
  seats_active: number;
  contract: string;
  churn_prob: number;
  ci_low: number;
  ci_high: number;
  risk_tier: string;
  cluster_id: number;
  is_anomaly: boolean;
  annual_value: number;
  arr_at_risk: number;
}

export interface IndividualSurvival {
  horizon_months: number;
  median_remaining_months: number | null;
  survival_12m: number;
  survival_24m: number;
  curve: { month: number; survival_prob: number }[];
}

export interface CustomerShap {
  customer_id: string;
  base_churn_prob: number;
  predicted_churn_prob: number;
  ci_low: number;
  ci_high: number;
  risk_tier: string;
  arr_at_risk: number;
  contributions: { feature: string; value: number; shap_contribution: number }[];
  individual_survival?: IndividualSurvival;
}

export interface ThresholdSim {
  threshold: number;
  accounts_flagged: number;
  pct_cohort_flagged: number;
  outreach_cost_total: number;
  expected_arr_at_risk_flagged: number;
  expected_arr_saved: number;
  net_arr_impact: number;
}

export interface BatchScoreResponse {
  scored_count: number;
  total_arr_at_risk: number;
  drift_report: { feature: string; ks_stat: number; p_value: number; drift_detected: boolean }[];
  predictions: {
    row_index: number;
    churn_prob: number;
    ci_low: number;
    ci_high: number;
    risk_tier: string;
    cluster_id: number;
    is_anomaly: boolean;
    arr_at_risk: number;
  }[];
}

export const api = {
  getModelCard() {
    return req<ModelCard>("/api/v1/model-card");
  },
  getCustomers(risk_tier = "") {
    return req<CustomerRow[]>(`/api/v1/customers${risk_tier ? `?risk_tier=${encodeURIComponent(risk_tier)}` : ""}`);
  },
  explainCustomer(idx: number) {
    return req<CustomerShap>(`/api/v1/customers/${idx}/explain`);
  },
  simulateThreshold(threshold: number, save_rate: number, outreach_cost: number) {
    return req<ThresholdSim>("/api/v1/simulate-threshold", {
      method: "POST",
      body: JSON.stringify({ threshold, save_rate, outreach_cost }),
    });
  },
  batchScore(file: File) {
    const form = new FormData();
    form.append("file", file);
    return req<BatchScoreResponse>("/api/v1/batch-score", { method: "POST", body: form });
  },
  retrain() {
    return req<ModelCard>("/api/v1/retrain", { method: "POST" });
  },
  predictWhatIf(payload: {
    tenure_months: number;
    monthly_spend: number;
    usage_drop_pct: number;
    support_tickets_30d: number;
    nps_score: number;
    seats_active: number;
    is_annual_contract: boolean;
    auto_renew: boolean;
  }) {
    return req<{
      churn_probability: number;
      ci_low: number;
      ci_high: number;
      risk_tier: string;
      arr_at_risk: number;
      individual_survival: IndividualSurvival;
    }>("/api/v1/predict", { method: "POST", body: JSON.stringify(payload) });
  },
  runChallengerGate() {
    return req<{
      promoted: boolean;
      decision: string;
      champion: { cv_roc_auc: number; calibrated_brier: number; version: string };
      challenger: { cv_roc_auc: number; calibrated_brier: number };
      deltas: { roc_auc_delta: number; brier_delta: number };
    }>("/api/v1/retrain/challenger", { method: "POST" });
  },
  listHistory() {
    return req<
      {
        id: string;
        filename: string;
        scored_count: number;
        total_arr_at_risk: number;
        drift_features_count: number;
        critical_accounts_count: number;
      }[]
    >("/api/v1/history");
  },
};
