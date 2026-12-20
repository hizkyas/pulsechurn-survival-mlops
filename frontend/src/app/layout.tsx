import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "PulseChurn — Survival Analysis, Calibration & Causal Uplift Studio",
  description:
    "Data Science platform combining Kaplan-Meier Survival Analysis, Isotonic Calibration, X-Learner Causal Uplift, Qini ROI optimization, and SHAP explainability.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
