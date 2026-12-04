import { useQuery } from "@tanstack/react-query";
import { createFileRoute } from "@tanstack/react-router";
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  Clock,
  Cpu,
  Layers,
  TrendingUp,
  Workflow,
  Zap,
} from "lucide-react";
import { useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { currency, number } from "../lib/format";
import { qk } from "../lib/queries";
import type { ModelMetric } from "../lib/types";

/** What each model's performanceTrend measures (the API sends only {period, value}). */
const TREND_METRIC: Record<string, string> = {
  churn: "ROC-AUC",
  clv: "Spearman rank correlation",
  segmentation: "Segment-only churn AUC",
  recommendation: "NDCG@10, discovery",
  forecasting: "30-day WAPE (lower is better)",
};
/** Badge colours per status. Grey for "Not monitored": no check ran, so neither good nor bad. */
const statusClass = (status: string) =>
  status === "Degraded"
    ? "bg-amber/15 text-amber border border-amber/30"
    : status === "Not monitored"
      ? "bg-secondary text-muted-foreground border border-border"
      : "bg-emerald-500/15 text-emerald-400 border border-emerald-500/30";
/** The batch job is the only way predictions (and retrained models) are produced. */
const RETRAIN_CMD = "uv run python -m ml.scoring.batch";
/** Plain count with k/M suffix (was compactCurrency(...).replace("£", "")). */
const compactNumber = (n: number) =>
  new Intl.NumberFormat("en-GB", { notation: "compact", maximumFractionDigits: 1 }).format(n);

export const Route = createFileRoute("/monitoring")({
  component: ModelMonitoringPage,
});

function ModelMonitoringPage() {
  const { data: models = [] } = useQuery(qk.models());
  const [selectedModelId, setSelectedModelId] = useState<string>("churn");

  const activeModel = useMemo(() => {
    return models.find((m) => m.id === selectedModelId) || models[0];
  }, [models, selectedModelId]);

  const fleetStats = useMemo(() => {
    if (!models.length)
      return { total: 0, healthy: 0, degraded: 0, notMonitored: 0, driftingFeatures: 0 };
    const healthy = models.filter((m) => m.status === "Healthy").length;
    const degraded = models.filter((m) => m.status === "Degraded").length;
    const notMonitored = models.filter((m) => m.status === "Not monitored").length;
    const driftingFeatures = models.flatMap((m) => m.drift).filter((d) => d.status === "Drifting").length;
    return {
      total: models.length,
      healthy,
      degraded,
      notMonitored,
      driftingFeatures,
    };
  }, [models]);

  // Drift is only known once the drift report exists (drift.json, read by the API). Until then,
  // "0 Drifting" would claim a check that never ran.
  const driftComputed = models.some((m) => m.drift.length > 0);
  const scoredOn = models[0]?.lastTrained.slice(0, 10);

  const formatMetricValue = (metric: ModelMetric) => {
    switch (metric.format) {
      case "ratio":
        return metric.value.toFixed(2);
      case "percent":
        return `${metric.value.toFixed(1)}%`;
      case "currency":
        return currency(metric.value);
      case "number":
      default:
        return number(metric.value);
    }
  };

  return (
    <div className="space-y-8 pb-12">
      <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between border-b border-border/40 pb-6">
        <div>
          <div className="flex items-center gap-2 text-xs font-mono text-brand uppercase tracking-wider mb-1">
            <Activity className="h-3.5 w-3.5 text-brand" />
            <span>MLOps Telemetry & Observability</span>
            <span className="text-muted-foreground">•</span>
            <span>Production Flight Deck</span>
          </div>
          <h1 className="text-2xl md:text-3xl font-bold font-sans tracking-tight text-foreground">
            Model Governance & Drift Monitoring
          </h1>
          <p className="text-sm text-muted-foreground mt-1 max-w-2xl">
            Batch models scored on 2011-12-10: held-out test metrics and prediction distributions.
            Input drift (PSI) vs the 2011-09-11 training snapshot is not computed (monitoring
            descoped).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {fleetStats.healthy > 0 && (
            <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 text-xs font-mono">
              <CheckCircle2 className="h-3.5 w-3.5" />
              <span>{fleetStats.healthy} Healthy</span>
            </div>
          )}
          {fleetStats.notMonitored > 0 && (
            <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-secondary/50 border border-border text-muted-foreground text-xs font-mono">
              <span>{fleetStats.notMonitored} Not monitored</span>
            </div>
          )}
          {fleetStats.degraded > 0 && (
            <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-amber/10 border border-amber/20 text-amber text-xs font-mono">
              <AlertTriangle className="h-3.5 w-3.5" />
              <span>{fleetStats.degraded} Degraded (Review)</span>
            </div>
          )}
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-secondary/50 border border-border text-xs font-mono text-muted-foreground">
            <Cpu className="h-3.5 w-3.5" />
            <span>Scored {scoredOn ?? "--"}</span>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>Active Model Fleet</span>
            <Workflow className="h-4 w-4 text-primary" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-foreground">
            {fleetStats.total} Models
          </div>
          <div className="mt-1 text-xs text-muted-foreground">
            Customer, Churn, CLV, Recs & Forecast
          </div>
        </div>

        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>Drift Warning Trigger</span>
            <AlertTriangle className="h-4 w-4 text-risk" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-risk">
            {driftComputed ? `${fleetStats.driftingFeatures} Drifting` : "Not computed"}
          </div>
          <div className="mt-1 text-xs text-muted-foreground">
            {driftComputed
              ? "Inputs with PSI ≥ 0.25 vs the training snapshot"
              : "Drift report not generated yet"}
          </div>
        </div>

        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>Predictions Stored</span>
            <Zap className="h-4 w-4 text-cyan" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-cyan">
            {compactNumber(models.reduce((acc, m) => acc + m.predictionCount, 0))}
          </div>
          <div className="mt-1 text-xs text-muted-foreground">
            Batch outputs across {models.length} models (not live calls)
          </div>
        </div>

        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>Refresh</span>
            <Clock className="h-4 w-4 text-brand" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-brand">On demand</div>
          <div className="mt-1 text-xs text-muted-foreground">
            Nothing runs on a schedule; rerun the batch job
          </div>
        </div>
      </div>

      <div className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-muted-foreground">
          Select Production Pipeline to Inspect:
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          {models.map((m) => {
            const isSelected = m.id === selectedModelId;
            return (
              <button
                key={m.id}
                onClick={() => setSelectedModelId(m.id)}
                className={`flex flex-col text-left p-3.5 rounded-lg border transition-all cursor-pointer ${
                  isSelected
                    ? "border-primary bg-primary/5 ring-1 ring-primary/40 shadow-sm"
                    : "border-border/60 bg-card hover:bg-secondary/40 hover:border-border"
                }`}
              >
                <div className="flex items-center justify-between w-full">
                  <span className="text-xs font-mono font-semibold text-muted-foreground">
                    {m.version}
                  </span>
                  <span
                    className={`inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-mono font-medium whitespace-nowrap ${statusClass(m.status)}`}
                  >
                    {m.status}
                  </span>
                </div>
                <div className="font-sans font-semibold text-sm text-foreground mt-2 truncate">
                  {m.name}
                </div>
                <div className="text-[11px] font-mono text-muted-foreground mt-1 truncate">
                  {m.inferenceLatencyMs > 0 ? `${m.inferenceLatencyMs.toFixed(2)} ms/row • ` : ""}
                  {compactNumber(m.predictionCount)} predictions
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {activeModel && (
        <div className="space-y-6">
          <div className="rounded-lg border border-border/60 bg-card p-6 flex flex-col lg:flex-row lg:items-center justify-between gap-6">
            <div className="space-y-1.5">
              <div className="flex items-center gap-3">
                <h2 className="text-xl font-bold font-sans text-foreground">{activeModel.name}</h2>
                <span className="px-2 py-0.5 rounded bg-secondary border border-border text-xs font-mono text-muted-foreground">
                  {activeModel.version}
                </span>
                <span
                  className={`px-2 py-0.5 rounded text-xs font-mono font-medium ${statusClass(activeModel.status)}`}
                >
                  {activeModel.status}
                </span>
              </div>
              <p className="text-xs font-mono text-muted-foreground">
                Algorithm: <span className="text-foreground">{activeModel.algorithm}</span> •
                Trained:{" "}
                <span className="text-foreground">{activeModel.lastTrained.slice(0, 10)}</span> •
                Batch scoring:{" "}
                <span className="text-foreground">
                  {activeModel.inferenceLatencyMs.toFixed(2)} ms per row
                </span>
              </p>
            </div>

            <div className="text-xs font-mono text-muted-foreground">
              <div className="mb-1">Retrain + rescore (offline):</div>
              <code className="px-2 py-1 rounded bg-secondary border border-border text-foreground">
                {RETRAIN_CMD}
              </code>
            </div>
          </div>

          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {activeModel.metrics.map((metric, idx) => (
              <div key={idx} className="rounded-lg border border-border/60 bg-card p-4 space-y-1">
                <div className="text-xs font-mono uppercase text-muted-foreground flex justify-between">
                  <span>{metric.label}</span>
                  {metric.target && (
                    <span className="text-[10px] text-muted-foreground">
                      Target: {metric.target}
                    </span>
                  )}
                </div>
                <div className="text-2xl font-bold font-mono text-foreground">
                  {formatMetricValue(metric)}
                </div>
                <div className="text-[11px] font-mono text-muted-foreground">
                  {metric.target
                    ? metric.value >= metric.target
                      ? "✓ Surpasses SLA target"
                      : "⚠ Below SLA threshold"
                    : "Current validated benchmark"}
                </div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 rounded-lg border border-border/60 bg-card p-5 space-y-4">
              <div className="flex items-center justify-between border-b border-border/40 pb-3">
                <div className="flex items-center gap-2">
                  <TrendingUp className="h-4 w-4 text-brand" />
                  <h3 className="text-sm font-semibold text-foreground">
                    Validation vs Held-out Test
                  </h3>
                </div>
                <span className="text-xs font-mono text-muted-foreground">
                  {TREND_METRIC[activeModel.id] ?? "Primary metric"}
                </span>
              </div>

              <div className="h-48 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart
                    data={activeModel.performanceTrend}
                    margin={{ top: 10, right: 10, left: -16, bottom: 0 }}
                  >
                    <defs>
                      <linearGradient id="metricGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="var(--brand)" stopOpacity={0.3} />
                        <stop offset="95%" stopColor="var(--brand)" stopOpacity={0.0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                    <XAxis
                      dataKey="period"
                      tick={{ fill: "var(--muted-foreground)", fontSize: 10 }}
                      tickLine={false}
                    />
                    <YAxis
                      domain={["auto", "auto"]}
                      tick={{ fill: "var(--muted-foreground)", fontSize: 10 }}
                      tickLine={false}
                    />
                    <Tooltip
                      content={({ active, payload }) => {
                        if (!active || !payload?.length) return null;
                        const d = payload[0].payload;
                        return (
                          <div className="bg-popover border border-border p-2 rounded shadow-md text-xs font-mono">
                            <div className="text-muted-foreground">{d.period}</div>
                            <div className="text-foreground font-bold mt-0.5">
                              {d.value.toFixed(3)}
                            </div>
                          </div>
                        );
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="value"
                      stroke="var(--brand)"
                      strokeWidth={2}
                      fillOpacity={1}
                      fill="url(#metricGrad)"
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>

              <div className="text-xs font-mono text-muted-foreground pt-2 border-t border-border/40 flex justify-between">
                <span>Validation: {activeModel.performanceTrend[0]?.value.toFixed(3) ?? "--"}</span>
                <span>
                  Test: {activeModel.performanceTrend.slice(-1)[0]?.value.toFixed(3) ?? "--"}
                </span>
              </div>
            </div>

            <div className="lg:col-span-5 rounded-lg border border-border/60 bg-card p-5 space-y-4">
              <div className="flex items-center justify-between border-b border-border/40 pb-3">
                <div className="flex items-center gap-2">
                  <Layers className="h-4 w-4 text-cyan" />
                  <h3 className="text-sm font-semibold text-foreground">
                    Output Prediction Spread
                  </h3>
                </div>
                <span className="text-xs font-mono text-muted-foreground">Cohort Histogram</span>
              </div>

              <div className="h-48 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={activeModel.predictionDistribution}
                    margin={{ top: 10, right: 8, left: -16, bottom: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                    <XAxis
                      dataKey="bucket"
                      tick={{ fill: "var(--muted-foreground)", fontSize: 10 }}
                      tickLine={false}
                    />
                    <YAxis
                      tick={{ fill: "var(--muted-foreground)", fontSize: 10 }}
                      tickLine={false}
                    />
                    <Tooltip
                      content={({ active, payload }) => {
                        if (!active || !payload?.length) return null;
                        const d = payload[0].payload;
                        return (
                          <div className="bg-popover border border-border p-2 rounded shadow-md text-xs font-mono">
                            <div className="text-muted-foreground">{d.bucket}</div>
                            <div className="text-foreground font-bold mt-0.5">
                              {number(d.count)} records
                            </div>
                          </div>
                        );
                      }}
                    />
                    <Bar dataKey="count" fill="var(--cyan)" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="text-xs font-mono text-muted-foreground pt-2 border-t border-border/40">
                {number(activeModel.predictionDistribution.reduce((a, b) => a + b.count, 0))}{" "}
                predictions by bucket, scoring snapshot 2011-12-10.
              </div>
            </div>
          </div>

          <div className="rounded-lg border border-border/60 bg-card overflow-hidden">
            <div className="p-4 border-b border-border/60 flex flex-col md:flex-row md:items-center justify-between gap-2">
              <div>
                <h3 className="text-base font-semibold text-foreground">
                  Feature Drift & Population Stability Index (PSI)
                </h3>
                <p className="text-xs text-muted-foreground mt-0.5">
                  Model inputs on the 2011-12-10 scoring snapshot vs the 2011-09-11 snapshot the
                  production model last trained on (same decile bins).
                </p>
              </div>

              <div className="flex items-center gap-3 text-xs font-mono">
                <span className="inline-flex items-center gap-1.5 text-emerald-400">
                  <span className="h-2 w-2 rounded-full bg-emerald-400" /> &lt;0.10 Stable
                </span>
                <span className="inline-flex items-center gap-1.5 text-amber">
                  <span className="h-2 w-2 rounded-full bg-amber" /> 0.10–0.25 Watch
                </span>
                <span className="inline-flex items-center gap-1.5 text-risk">
                  <span className="h-2 w-2 rounded-full bg-risk" /> ≥0.25 Drifting
                </span>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs font-mono">
                <thead>
                  <tr className="border-b border-border/60 bg-secondary/20 text-muted-foreground uppercase">
                    <th className="py-2.5 px-4 text-left">Feature Name</th>
                    <th className="py-2.5 px-4 text-left">Population Stability Index (PSI)</th>
                    <th className="py-2.5 px-4 text-center">Drift Status</th>
                    <th className="py-2.5 px-4 text-left">Impact Description</th>
                    <th className="py-2.5 px-4 text-right">Recommended Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/30">
                  {activeModel.drift.length === 0 && (
                    <tr>
                      <td
                        colSpan={5}
                        className="py-6 px-4 text-center text-muted-foreground font-sans"
                      >
                        No drift report for this model yet.
                      </td>
                    </tr>
                  )}
                  {activeModel.drift.map((driftItem, idx) => {
                    const isDrifting = driftItem.status === "Drifting";
                    const isWatch = driftItem.status === "Watch";
                    const psiPct = Math.min(100, Math.round((driftItem.psi / 0.35) * 100));

                    return (
                      <tr key={idx} className="hover:bg-secondary/20 transition-colors">
                        <td className="py-3 px-4 font-semibold text-foreground">
                          {driftItem.feature}
                        </td>
                        <td className="py-3 px-4">
                          <div className="flex items-center gap-3">
                            <span className="font-bold text-foreground w-10">
                              {driftItem.psi.toFixed(2)}
                            </span>
                            <div className="w-32 bg-secondary rounded-full h-1.5 overflow-hidden">
                              <div
                                className={`h-full rounded-full ${
                                  isDrifting
                                    ? "bg-risk"
                                    : isWatch
                                      ? "bg-amber"
                                      : "bg-emerald-400"
                                }`}
                                style={{ width: `${psiPct}%` }}
                              />
                            </div>
                          </div>
                        </td>
                        <td className="py-3 px-4 text-center">
                          <span
                            className={`inline-block px-2 py-0.5 rounded text-[10px] font-semibold ${
                              isDrifting
                                ? "bg-risk/15 text-risk border border-risk/30"
                                : isWatch
                                  ? "bg-amber/15 text-amber border border-amber/30"
                                  : "bg-emerald-500/15 text-emerald-400 border border-emerald-500/30"
                            }`}
                          >
                            {driftItem.status}
                          </span>
                        </td>
                        <td className="py-3 px-4 text-muted-foreground font-sans text-xs">
                          {isDrifting
                            ? "Large shift vs the training snapshot (covariate shift)."
                            : isWatch
                              ? "Moderate shift; recheck at the next scoring run."
                              : "Close to the training snapshot."}
                        </td>
                        <td className="py-3 px-4 text-right">
                          <span
                            className={`text-[11px] font-semibold ${
                              isDrifting
                                ? "text-risk"
                                : isWatch
                                  ? "text-amber"
                                  : "text-muted-foreground"
                            }`}
                          >
                            {isDrifting
                              ? "Check performance, consider retraining"
                              : isWatch
                                ? "Recheck next run"
                                : "None"}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
