const API_BASE = process.env.NEXT_PUBLIC_API_URL || "";

async function req<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers || {});
  if (options.body && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");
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
  cohort_size: number;
  churn_rate_pct: number;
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
    curves: {
      overall: SurvivalPoint[];
      annual_contract: SurvivalPoint[];
      monthly_contract: SurvivalPoint[];
      high_risk: SurvivalPoint[];
      low_risk: SurvivalPoint[];
    };
  };
  causal_uplift: {
    selected_model: string;
    t_learner_auuc: number;
    x_learner_auuc: number;
    overall_ate_pct: number;
    qini_curve: { pct_targeted: number; model_uplift: number; random_uplift: number }[];
    segment_counts: Record<string, number>;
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
  uplift_cate: number;
  segment: string;
  annual_value: number;
}

export interface CustomerShap {
  customer_id: string;
  base_churn_prob: number;
  predicted_churn_prob: number;
  uplift_cate: number;
  segment: string;
  contributions: { feature: string; value: number; shap_contribution: number }[];
}

export interface RoiSimulation {
  budget: number;
  offer_cost: number;
  customers_targeted: number;
  total_spend: number;
  uplift_strategy: { expected_customers_saved: number; expected_revenue_saved: number; net_roi_dollars: number };
  naive_high_churn_strategy: { expected_customers_saved: number; expected_revenue_saved: number; net_roi_dollars: number };
  incremental_lift_dollars: number;
}

export const api = {
  getModelCard() {
    return req<ModelCard>("/api/v1/model-card");
  },
  getCustomers(segment = "") {
    return req<CustomerRow[]>(`/api/v1/customers${segment ? `?segment=${encodeURIComponent(segment)}` : ""}`);
  },
  explainCustomer(idx: number) {
    return req<CustomerShap>(`/api/v1/customers/${idx}/explain`);
  },
  simulateRoi(budget: number, offer_cost: number) {
    return req<RoiSimulation>("/api/v1/simulate-roi", {
      method: "POST",
      body: JSON.stringify({ budget, offer_cost, ltv_months: 12 }),
    });
  },
  predict(payload: Record<string, unknown>) {
    return req<{ churn_probability: number; uplift_cate: number; segment: string; recommended_action: string }>(
      "/api/v1/predict",
      { method: "POST", body: JSON.stringify(payload) }
    );
  },
  retrain() {
    return req<ModelCard>("/api/v1/retrain", { method: "POST" });
  },
};
