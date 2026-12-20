import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "PulseChurn — Survival Analysis, Calibration & Churn Intelligence Studio",
  description:
    "Enterprise Data Science platform combining Kaplan-Meier Survival Analysis, Hazard Ratios, Isotonic Calibration, Conformal Uncertainty, KS Drift & SHAP.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
