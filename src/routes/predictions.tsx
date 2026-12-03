import { useQuery } from "@tanstack/react-query";
import { createFileRoute, Link } from "@tanstack/react-router";
import {
  AlertTriangle,
  ArrowRight,
  BrainCircuit,
  Calculator,
  CheckCircle2,
  Clock,
  Coins,
  Cpu,
  ExternalLink,
  Flame,
  Layers,
  Search,
  Sliders,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { compactCurrency, currency, number, percent } from "../lib/format";
import { qk } from "../lib/queries";
import type {
  MLModel,
  RiskLevel,
  SimDriverKey,
  SimulationOverrides,
  SimulationResult,
} from "../lib/types";

export const Route = createFileRoute("/predictions")({
  component: PredictionsPage,
});

type TabType = "churn" | "clv" | "recommendations";

function PredictionsPage() {
  const [activeTab, setActiveTab] = useState<TabType>("churn");

  const { data: churnList = [] } = useQuery(qk.churn());
  const { data: clvList = [] } = useQuery(qk.clv());
  const { data: recsList = [] } = useQuery(qk.recommendations());
  const { data: customers = [] } = useQuery(qk.customers());
  const { data: products = [] } = useQuery(qk.products());
  const { data: models = [] } = useQuery(qk.models());
  const { data: riskDist = [] } = useQuery(qk.risk());

  const customerMap = useMemo(() => {
    return new Map(customers.map((c) => [c.id, c]));
  }, [customers]);

  const productMap = useMemo(() => {
    return new Map(products.map((p) => [p.id, p]));
  }, [products]);

  const churnModel = models.find((m) => m.id === "churn");
  const clvModel = models.find((m) => m.id === "clv");
  const recModel = models.find((m) => m.id === "recommendation"); // API id (was "recommender": never matched)

  return (
    <div className="space-y-8 pb-12">
      <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between border-b border-border/40 pb-6">
        <div>
          <div className="flex items-center gap-2 text-xs font-mono text-primary uppercase tracking-wider mb-1">
            <BrainCircuit className="h-3.5 w-3.5 text-primary" />
            <span>ML Inference Engine</span>
            <span className="text-muted-foreground">•</span>
            <span>Batch & Real-time Scoring</span>
          </div>
          <h1 className="text-2xl md:text-3xl font-bold font-sans tracking-tight text-foreground">
            Inference & Predictive Analytics
          </h1>
          <p className="text-sm text-muted-foreground mt-1 max-w-2xl">
            Live machine learning predictions for customer churn probability, 90-day Customer
            Lifetime Value projections, and personalized next-best-offer recommendations.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 text-xs font-mono">
            <span className="relative flex h-2 w-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
              <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
            </span>
            Serving Online
          </div>
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-secondary/50 border border-border text-xs font-mono text-muted-foreground">
            <Cpu className="h-3.5 w-3.5 text-muted-foreground" />
            Batch scores + live what-if
          </div>
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-secondary/50 border border-border text-xs font-mono text-muted-foreground">
            <Clock className="h-3.5 w-3.5 text-muted-foreground" />
            Updated Today
          </div>
        </div>
      </div>

      <div className="flex items-center gap-2 border-b border-border/40 overflow-x-auto pb-px">
        <button
          onClick={() => setActiveTab("churn")}
          className={`flex items-center gap-2 px-4 py-2.5 text-sm font-medium border-b-2 transition-colors whitespace-nowrap cursor-pointer ${
            activeTab === "churn"
              ? "border-primary text-primary"
              : "border-transparent text-muted-foreground hover:text-foreground hover:border-border"
          }`}
        >
          <Flame className="h-4 w-4" />
          <span>Churn Risk Scoring</span>
          <span className="ml-1.5 px-1.5 py-0.2 rounded bg-risk/10 text-risk border border-risk/20 text-[10px] font-mono">
            {churnList.length} Flagged
          </span>
        </button>

        <button
          onClick={() => setActiveTab("clv")}
          className={`flex items-center gap-2 px-4 py-2.5 text-sm font-medium border-b-2 transition-colors whitespace-nowrap cursor-pointer ${
            activeTab === "clv"
              ? "border-primary text-primary"
              : "border-transparent text-muted-foreground hover:text-foreground hover:border-border"
          }`}
        >
          <TrendingUp className="h-4 w-4" />
          <span>Customer Lifetime Value (90d)</span>
          <span className="ml-1.5 px-1.5 py-0.2 rounded bg-brand/10 text-brand border border-brand/20 text-[10px] font-mono">
            GBM Regressor
          </span>
        </button>

        <button
          onClick={() => setActiveTab("recommendations")}
          className={`flex items-center gap-2 px-4 py-2.5 text-sm font-medium border-b-2 transition-colors whitespace-nowrap cursor-pointer ${
            activeTab === "recommendations"
              ? "border-primary text-primary"
              : "border-transparent text-muted-foreground hover:text-foreground hover:border-border"
          }`}
        >
          <Sparkles className="h-4 w-4" />
          <span>Next-Best-Offer Recommender</span>
          <span className="ml-1.5 px-1.5 py-0.2 rounded bg-violet/10 text-violet border border-violet/20 text-[10px] font-mono">
            Item-item CF
          </span>
        </button>
      </div>

      {activeTab === "churn" && (
        <ChurnPredictionView
          churnList={churnList}
          customerMap={customerMap}
          model={churnModel}
          highRiskCount={riskDist.find((r) => r.level === "High")?.count}
        />
      )}

      {activeTab === "clv" && (
        <ClvPredictionView
          clvList={clvList}
          customerMap={customerMap}
          model={clvModel}
        />
      )}

      {activeTab === "recommendations" && (
        <RecommendationsView
          recsList={recsList}
          customerMap={customerMap}
          productMap={productMap}
          model={recModel}
        />
      )}
    </div>
  );
}

function ChurnPredictionView({
  churnList,
  customerMap,
  model,
  highRiskCount,
}: {
  churnList: any[];
  customerMap: Map<string, any>;
  model: MLModel | undefined;
  highRiskCount: number | undefined;
}) {
  const [search, setSearch] = useState("");
  const [filterRisk, setFilterRisk] = useState<RiskLevel | "All">("All");
  // What-if state lives here (not inside the panel) because the Score Distribution chart next
  // to the panel also reads the simulated probability to highlight its bar.
  const what = useWhatIf();

  const filteredPredictions = useMemo(() => {
    return churnList.filter((item: any) => {
      const cust = customerMap.get(item.customerId);
      const matchesSearch =
        !search ||
        item.customerId.toLowerCase().includes(search.toLowerCase()) ||
        cust?.segment.toLowerCase().includes(search.toLowerCase()) ||
        cust?.country.toLowerCase().includes(search.toLowerCase());
      const matchesRisk = filterRisk === "All" || item.riskLevel === filterRisk;
      return matchesSearch && matchesRisk;
    });
  }, [churnList, customerMap, search, filterRisk]);

  // Which of the 6 bars (sixths of probability) the simulated customer falls in; -1 = none yet.
  const simBucket = what.result ? Math.min(5, Math.floor(what.result.churnProbability * 6)) : -1;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>High Churn Risk</span>
            <AlertTriangle className="h-4 w-4 text-risk" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-risk">
            {highRiskCount !== undefined ? number(highRiskCount) : "--"}
          </div>
          <div className="mt-1 text-xs text-muted-foreground">
            Customers at &ge;67% (top risk band, thirds)
          </div>
        </div>

        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>Model ROC-AUC</span>
            <CheckCircle2 className="h-4 w-4 text-brand" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-foreground">
            {metricOf(model, "test_roc_auc")?.toFixed(3) ?? "--"}
          </div>
          <div className="mt-1 text-xs text-muted-foreground font-mono">
            Held-out test quarter (recency-only baseline 0.603 on active)
          </div>
        </div>

        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>Algorithm</span>
            <Cpu className="h-4 w-4 text-primary" />
          </div>
          <div className="mt-2 text-sm font-semibold font-mono text-foreground">
            {model?.algorithm ?? "--"}
          </div>
          <div className="mt-1 text-xs text-muted-foreground font-mono">
            Version {model?.version ?? "--"}
          </div>
        </div>

        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>Revenue at High Risk</span>
            <Coins className="h-4 w-4 text-amber" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-amber">
            {compactCurrency(
              churnList
                .filter((c: any) => c.riskLevel === "High")
                .reduce((acc: number, c: any) => acc + (customerMap.get(c.customerId)?.monetary || 0), 0),
            )}
          </div>
          <div className="mt-1 text-xs text-muted-foreground">Historic lifetime spend</div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <WhatIfPanel
          mode="churn"
          what={what}
          customerOptions={filteredPredictions.slice(0, 15).map((item: any) => ({
            id: item.customerId,
            label: `${item.customerId} · ${item.riskLevel} · ${Math.round(item.churnProbability * 100)}%`,
          }))}
        />

        <div className="lg:col-span-5 rounded-lg border border-border/60 bg-card p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-border/40 pb-3">
            <h2 className="text-base font-semibold text-foreground">Score Distribution</h2>
            <span className="text-xs font-mono text-muted-foreground">Global Cohort</span>
          </div>

          <p className="text-xs text-muted-foreground">
            All {model ? number(model.predictionCount) : "--"} scored customers by churn probability.
            {what.result && (
              <>
                {" "}Highlighted: the simulated customer ({percent(what.result.churnProbability)}).
              </>
            )}
          </p>

          <div className="h-44 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={model?.predictionDistribution ?? []}
                margin={{ top: 8, right: 8, left: -16, bottom: 0 }}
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
                        <div className="text-muted-foreground">Prob Range: {d.bucket}</div>
                        <div className="text-foreground font-bold mt-1">
                          {number(d.count)} customers
                        </div>
                      </div>
                    );
                  }}
                />
                <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                  {(model?.predictionDistribution ?? []).map((_entry, index) => {
                    // Sixths: bars 0-1 Low (<1/3), 2-3 Medium, 4-5 High (>=2/3): one band per colour.
                    const color =
                      index >= 4 ? "var(--risk)" : index >= 2 ? "var(--amber)" : "var(--brand)";
                    const dim = simBucket >= 0 && index !== simBucket;
                    return <Cell key={`cell-${index}`} fill={color} fillOpacity={dim ? 0.3 : 1} />;
                  })}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="flex items-center justify-between text-xs font-mono pt-2 border-t border-border/40 text-muted-foreground">
            <span className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-brand" /> Low (&lt;33%)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-amber" /> Medium (33–67%)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-risk" /> High (&ge;67%)
            </span>
          </div>
        </div>
      </div>

      <div className="rounded-lg border border-border/60 bg-card overflow-hidden">
        <div className="p-4 border-b border-border/60 flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-foreground">Scored Customer Cohort</h3>
            <p className="text-xs text-muted-foreground mt-0.5">
              Top prioritized customers ranked by model-estimated churn likelihood.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-muted-foreground" />
              <input
                type="text"
                placeholder="Search Customer ID or Segment..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                className="pl-8 pr-3 py-1.5 bg-secondary/40 border border-border rounded-md text-xs font-mono text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary w-56"
              />
            </div>

            <select
              value={filterRisk}
              onChange={(e) => setFilterRisk(e.target.value as any)}
              className="bg-secondary/40 border border-border rounded-md px-2.5 py-1.5 text-xs font-mono text-foreground focus:outline-none"
            >
              <option value="All">All Risk Levels</option>
              <option value="High">High Risk Only</option>
              <option value="Medium">Medium Risk Only</option>
              <option value="Low">Low Risk Only</option>
            </select>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-border/60 bg-secondary/20 text-muted-foreground font-mono uppercase">
                <th className="py-2.5 px-4 text-left">Customer</th>
                <th className="py-2.5 px-4 text-left">Segment</th>
                <th className="py-2.5 px-4 text-right">Recency</th>
                <th className="py-2.5 px-4 text-right">Total Spend</th>
                <th className="py-2.5 px-4 text-left">Churn Probability</th>
                <th className="py-2.5 px-4 text-center">Risk Level</th>
                <th className="py-2.5 px-4 text-left">Prescribed Action</th>
                <th className="py-2.5 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/30 font-mono">
              {filteredPredictions.slice(0, 15).map((item: any) => {
                const cust = customerMap.get(item.customerId);
                const probPct = Math.round(item.churnProbability * 100);
                return (
                  <tr key={item.customerId} className="hover:bg-secondary/20 transition-colors">
                    <td className="py-3 px-4 font-semibold text-foreground">
                      <Link
                        to="/customers/$id"
                        params={{ id: item.customerId }}
                        className="hover:text-primary transition-colors inline-flex items-center gap-1"
                      >
                        {item.customerId}
                        <ExternalLink className="h-3 w-3 text-muted-foreground" />
                      </Link>
                    </td>
                    <td className="py-3 px-4 text-muted-foreground font-sans">
                      {cust?.segment || "Unknown"}
                    </td>
                    <td className="py-3 px-4 text-right text-foreground">
                      {cust ? `${cust.recencyDays}d ago` : "—"}
                    </td>
                    <td className="py-3 px-4 text-right text-foreground">
                      {cust ? currency(cust.monetary) : "—"}
                    </td>
                    <td className="py-3 px-4">
                      <div className="w-36 flex items-center gap-2">
                        <div className="flex-1 bg-secondary rounded-full h-1.5 overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              item.riskLevel === "High"
                                ? "bg-risk"
                                : item.riskLevel === "Medium"
                                  ? "bg-amber"
                                  : "bg-emerald-400"
                            }`}
                            style={{ width: `${probPct}%` }}
                          />
                        </div>
                        <span className="text-[11px] text-foreground w-8 text-right">
                          {probPct}%
                        </span>
                      </div>
                    </td>
                    <td className="py-3 px-4 text-center">
                      <span
                        className={`inline-block px-2 py-0.5 rounded text-[10px] font-semibold ${
                          item.riskLevel === "High"
                            ? "bg-risk/15 text-risk border border-risk/30"
                            : item.riskLevel === "Medium"
                              ? "bg-amber/15 text-amber border border-amber/30"
                              : "bg-emerald-500/15 text-emerald-400 border border-emerald-500/30"
                        }`}
                      >
                        {item.riskLevel}
                      </span>
                    </td>
                    <td className="py-3 px-4 text-muted-foreground font-sans text-xs">
                      {item.riskLevel === "High"
                        ? "Urgent Winback Voucher"
                        : item.riskLevel === "Medium"
                          ? "Engagement Newsletter"
                          : "VIP Retention Flow"}
                    </td>
                    <td className="py-3 px-4 text-right">
                      <Link
                        to="/customers/$id"
                        params={{ id: item.customerId }}
                        className="inline-flex items-center gap-1 text-[11px] text-primary hover:underline"
                      >
                        Profile <ArrowRight className="h-3 w-3" />
                      </Link>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

function ClvPredictionView({
  clvList,
  customerMap,
  model,
}: {
  clvList: any[];
  customerMap: Map<string, any>;
  model: MLModel | undefined;
}) {
  const [search, setSearch] = useState("");
  const what = useWhatIf();

  // Population split from the model card (all scored customers, not just the top-500 list).
  const dist = model?.predictionDistribution ?? [];
  const distTotal = dist.reduce((a, b) => a + b.count, 0);
  const highValueShare = distTotal ? dist.slice(3).reduce((a, b) => a + b.count, 0) / distTotal : 0; // >= £1k
  const medianBucket = (() => {
    let cum = 0;
    for (const b of dist) {
      cum += b.count;
      if (cum >= distTotal / 2) return b.bucket;
    }
    return "--";
  })();
  // Bars: <£100, £100-500, £500-1k, £1k-5k, >£5k. Which one holds the simulated value?
  const simBucket = what.result
    ? [100, 500, 1000, 5000].filter((edge) => what.result!.predictedValue90d >= edge).length
    : -1;

  const totalProjectedSpend = useMemo(() => {
    return clvList.reduce((acc: number, item: any) => acc + item.predictedValue, 0);
  }, [clvList]);

  const avgProjected = clvList.length ? totalProjectedSpend / clvList.length : 0;

  const filteredClv = useMemo(() => {
    return clvList.filter((item: any) => {
      const cust = customerMap.get(item.customerId);
      return (
        !search ||
        item.customerId.toLowerCase().includes(search.toLowerCase()) ||
        cust?.segment.toLowerCase().includes(search.toLowerCase())
      );
    });
  }, [clvList, customerMap, search]);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>90-Day Value · Top 500</span>
            <Coins className="h-4 w-4 text-brand" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-brand">
            {compactCurrency(totalProjectedSpend)}
          </div>
          <div className="mt-1 text-xs text-muted-foreground">Predicted spend, highest-value customers</div>
        </div>

        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>Avg 90d · Top 500</span>
            <TrendingUp className="h-4 w-4 text-cyan" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-foreground">
            {currency(avgProjected)}
          </div>
          <div className="mt-1 text-xs text-muted-foreground">Per customer in that list</div>
        </div>

        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>Rank Correlation (Test)</span>
            <CheckCircle2 className="h-4 w-4 text-primary" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-foreground">
            {metricOf(model, "test_spearman")?.toFixed(3) ?? "--"}
          </div>
          <div className="mt-1 text-xs text-muted-foreground font-mono">
            Spearman · MAE {metricOf(model, "test_mae") !== undefined ? currency(metricOf(model, "test_mae")!) : "--"} per customer
          </div>
        </div>

        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>Algorithm</span>
            <Cpu className="h-4 w-4 text-violet" />
          </div>
          <div className="mt-2 text-sm font-semibold font-mono text-foreground">
            {model?.algorithm ?? "--"}
          </div>
          <div className="mt-1 text-xs text-muted-foreground font-mono">
            {model?.version ?? "--"} • 90-day horizon
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <WhatIfPanel
          mode="clv"
          what={what}
          customerOptions={filteredClv.slice(0, 15).map((item: any) => ({
            id: item.customerId,
            label: `${item.customerId} · ${currency(item.predictedValue)}`,
          }))}
        />

        <div className="lg:col-span-5 rounded-lg border border-border/60 bg-card p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-border/40 pb-3">
            <h2 className="text-base font-semibold text-foreground">CLV Bracket Split</h2>
            <span className="text-xs font-mono text-muted-foreground">Model Output</span>
          </div>

          <div className="h-44 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={dist}
                margin={{ top: 8, right: 8, left: -16, bottom: 0 }}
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
                        <div className="text-muted-foreground">Value bracket: {d.bucket}</div>
                        <div className="text-foreground font-bold mt-1">
                          {number(d.count)} customers
                        </div>
                      </div>
                    );
                  }}
                />
                <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                  {dist.map((_b, index) => (
                    <Cell
                      key={`clv-${index}`}
                      fill="var(--cyan)"
                      fillOpacity={simBucket >= 0 && index !== simBucket ? 0.3 : 1}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="text-xs text-muted-foreground font-mono pt-2 border-t border-border/40 flex justify-between">
            <span>Predicted &ge; £1k: {percent(highValueShare)}</span>
            <span>Median bracket: {medianBucket}</span>
          </div>
        </div>
      </div>

      <div className="rounded-lg border border-border/60 bg-card overflow-hidden">
        <div className="p-4 border-b border-border/60 flex items-center justify-between">
          <div>
            <h3 className="text-base font-semibold text-foreground">Top Projected CLV Customers</h3>
            <p className="text-xs text-muted-foreground mt-0.5">
              Ranked by predicted forward revenue over the upcoming 90-day window.
            </p>
          </div>
          <div className="relative">
            <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-muted-foreground" />
            <input
              type="text"
              placeholder="Search Customer..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="pl-8 pr-3 py-1.5 bg-secondary/40 border border-border rounded-md text-xs font-mono text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary w-52"
            />
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs font-mono">
            <thead>
              <tr className="border-b border-border/60 bg-secondary/20 text-muted-foreground uppercase">
                <th className="py-2.5 px-4 text-left">Customer</th>
                <th className="py-2.5 px-4 text-left font-sans">Segment</th>
                <th className="py-2.5 px-4 text-right">Historic Spend</th>
                <th className="py-2.5 px-4 text-right text-cyan font-bold">Predicted 90d Value</th>
                <th className="py-2.5 px-4 text-right">Horizon</th>
                <th className="py-2.5 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/30">
              {filteredClv.slice(0, 15).map((item: any) => {
                const cust = customerMap.get(item.customerId);
                return (
                  <tr key={item.customerId} className="hover:bg-secondary/20 transition-colors">
                    <td className="py-3 px-4 font-semibold text-foreground">
                      <Link
                        to="/customers/$id"
                        params={{ id: item.customerId }}
                        className="hover:text-primary transition-colors inline-flex items-center gap-1"
                      >
                        {item.customerId}
                        <ExternalLink className="h-3 w-3 text-muted-foreground" />
                      </Link>
                    </td>
                    <td className="py-3 px-4 text-muted-foreground font-sans">
                      {cust?.segment || "Unknown"}
                    </td>
                    <td className="py-3 px-4 text-right text-foreground">
                      {cust ? currency(cust.monetary) : "—"}
                    </td>
                    <td className="py-3 px-4 text-right text-cyan font-bold text-sm">
                      {currency(item.predictedValue)}
                    </td>
                    <td className="py-3 px-4 text-right text-muted-foreground">
                      {item.horizonDays} days
                    </td>
                    <td className="py-3 px-4 text-right">
                      <Link
                        to="/customers/$id"
                        params={{ id: item.customerId }}
                        className="inline-flex items-center gap-1 text-[11px] text-primary hover:underline"
                      >
                        Profile <ArrowRight className="h-3 w-3" />
                      </Link>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

function RecommendationsView({
  recsList,
  customerMap,
  productMap,
  model,
}: {
  recsList: any[];
  customerMap: Map<string, any>;
  productMap: Map<string, any>;
  model: any;
}) {
  const [search, setSearch] = useState("");

  const filteredRecs = useMemo(() => {
    return recsList.filter((item: any) => {
      const cust = customerMap.get(item.customerId);
      const prod = productMap.get(item.productId);
      return (
        !search ||
        item.customerId.toLowerCase().includes(search.toLowerCase()) ||
        item.productDescription.toLowerCase().includes(search.toLowerCase()) ||
        cust?.segment.toLowerCase().includes(search.toLowerCase()) ||
        prod?.category?.toLowerCase().includes(search.toLowerCase())
      );
    });
  }, [recsList, customerMap, productMap, search]);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>Recommendations Served</span>
            <Sparkles className="h-4 w-4 text-violet" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-violet">
            {recsList.length} Active
          </div>
          <div className="mt-1 text-xs text-muted-foreground">Next-best product pairings</div>
        </div>

        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>NDCG@10 · Discovery</span>
            <CheckCircle2 className="h-4 w-4 text-brand" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-foreground">
            {metricOf(model, "test_ndcg10_new")?.toFixed(3) ?? "--"}
          </div>
          <div className="mt-1 text-xs text-muted-foreground">
            Held-out test · popularity baseline 0.055
          </div>
        </div>

        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>Hit Rate@10 · Discovery</span>
            <Layers className="h-4 w-4 text-cyan" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-cyan">
            {metricOf(model, "test_hit_rate10_new") !== undefined
              ? `${metricOf(model, "test_hit_rate10_new")!.toFixed(0)}%`
              : "--"}
          </div>
          <div className="mt-1 text-xs text-muted-foreground">
            Customers with &ge;1 new product bought from their top 10
          </div>
        </div>

        <div className="rounded-lg border border-border/60 bg-card p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground font-mono uppercase">
            <span>Algorithm</span>
            <Cpu className="h-4 w-4 text-primary" />
          </div>
          <div className="mt-2 text-sm font-semibold font-mono text-foreground">
            {model?.algorithm ?? "--"}
          </div>
          <div className="mt-1 text-xs text-muted-foreground font-mono">
            {model?.version ?? "--"} • Collaborative filtering
          </div>
        </div>
      </div>

      <div className="rounded-lg border border-border/60 bg-card overflow-hidden">
        <div className="p-4 border-b border-border/60 flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-foreground">
              Automated Next-Best-Offer Feed
            </h3>
            <p className="text-xs text-muted-foreground mt-0.5">
              Personalized candidate recommendations ranked by collaborative filtering confidence.
            </p>
          </div>

          <div className="relative">
            <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-muted-foreground" />
            <input
              type="text"
              placeholder="Filter by Customer or Product..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="pl-8 pr-3 py-1.5 bg-secondary/40 border border-border rounded-md text-xs font-mono text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary w-60"
            />
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs font-mono">
            <thead>
              <tr className="border-b border-border/60 bg-secondary/20 text-muted-foreground uppercase">
                <th className="py-2.5 px-4 text-left">Target Customer</th>
                <th className="py-2.5 px-4 text-left font-sans">Segment</th>
                <th className="py-2.5 px-4 text-left">Recommended Product</th>
                <th className="py-2.5 px-4 text-left font-sans">Category</th>
                <th className="py-2.5 px-4 text-right">Affinity Match</th>
                <th className="py-2.5 px-4 text-right">Price</th>
                <th className="py-2.5 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/30">
              {filteredRecs.map((item: any) => {
                const cust = customerMap.get(item.customerId);
                const prod = productMap.get(item.productId);
                const scorePct = Math.round(item.score * 100);
                return (
                  <tr key={`${item.customerId}-${item.productId}`} className="hover:bg-secondary/20 transition-colors">
                    <td className="py-3 px-4 font-semibold text-foreground">
                      <Link
                        to="/customers/$id"
                        params={{ id: item.customerId }}
                        className="hover:text-primary transition-colors inline-flex items-center gap-1"
                      >
                        {item.customerId}
                        <ExternalLink className="h-3 w-3 text-muted-foreground" />
                      </Link>
                    </td>
                    <td className="py-3 px-4 text-muted-foreground font-sans">
                      {cust?.segment || "Active"}
                    </td>
                    <td className="py-3 px-4 font-sans font-medium text-foreground">
                      <Link
                        to="/products/$id"
                        params={{ id: item.productId }}
                        className="hover:text-primary transition-colors inline-flex items-center gap-1"
                      >
                        {item.productDescription}
                      </Link>
                    </td>
                    <td className="py-3 px-4 text-muted-foreground font-sans">
                      {prod?.category || "General"}
                    </td>
                    <td className="py-3 px-4 text-right">
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-violet/10 text-violet border border-violet/20 font-bold">
                        {scorePct}% match
                      </span>
                    </td>
                    <td className="py-3 px-4 text-right text-foreground">
                      {prod ? currency(prod.unitPrice) : "—"}
                    </td>
                    <td className="py-3 px-4 text-right">
                      <Link
                        to="/products/$id"
                        params={{ id: item.productId }}
                        className="inline-flex items-center gap-1 text-[11px] text-primary hover:underline"
                      >
                        Inspect Product <ArrowRight className="h-3 w-3" />
                      </Link>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

/* ============================================================================================
 * What-if simulator (D31): shared by the Churn and CLV tabs.
 *
 * Data flow:  slider move -> overrides state -> (150 ms debounce) -> qk.simulate(...) query
 *             -> api.simulate -> GET /api/v1/simulate -> production models re-score ONE real
 *             customer -> SimulationResult -> panel numbers + highlighted distribution bar.
 * Concept: individual conditional expectation (ICE): move one input, hold the others at the
 * customer's real values, and read how the model's output responds.
 * ========================================================================================== */

/** Look a metric up by its stable API key (labels are for display and may change). */
function metricOf(model: MLModel | undefined, key: string): number | undefined {
  return model?.metrics.find((m) => m.key === key)?.value;
}

/** Return `value` only after it has stopped changing for `ms`: dragging a slider fires dozens
 * of change events per second, but we only want to ask the API once the hand pauses. */
function useDebouncedValue<T>(value: T, ms: number): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), ms);
    return () => clearTimeout(timer); // a newer value cancels the pending update
  }, [value, ms]);
  return settled;
}

type WhatIf = {
  customerId: string | undefined;
  overrides: SimulationOverrides;
  result: SimulationResult | undefined;
  isFetching: boolean;
  isError: boolean;
  error: Error | null;
  selectCustomer: (id: string | undefined) => void;
  setOverride: (key: SimDriverKey, value: number) => void;
  reset: () => void;
};

/** State + query for one what-if session. `undefined` customer = the API's typical customer. */
function useWhatIf(): WhatIf {
  const [customerId, setCustomerId] = useState<string | undefined>(undefined);
  const [overrides, setOverrides] = useState<SimulationOverrides>({});
  const settled = useDebouncedValue(overrides, 150);
  const { data, isFetching, isError, error } = useQuery({
    ...qk.simulate(customerId, settled),
    retry: false, // a 404 (unknown id) will not fix itself: fail fast instead of retrying 3x
  });
  return {
    customerId,
    overrides,
    result: data,
    isFetching,
    isError,
    error,
    // A new customer starts from THEIR real values, so earlier slider moves are dropped.
    selectCustomer: (id) => {
      setCustomerId(id);
      setOverrides({});
    },
    setOverride: (key, value) => setOverrides((prev) => ({ ...prev, [key]: value })),
    reset: () => setOverrides({}),
  };
}

const MONEY_DRIVERS: SimDriverKey[] = ["spend_90d", "aov"];
const fmtDriver = (key: SimDriverKey, v: number) =>
  MONEY_DRIVERS.includes(key) ? currency(v) : `${Math.round(v)}${key === "recency_days" ? " d" : ""}`;

const riskTone = (level: RiskLevel | undefined) =>
  level === "High"
    ? "text-risk border-risk/30 bg-risk/10"
    : level === "Medium"
      ? "text-amber border-amber/30 bg-amber/10"
      : "text-emerald-400 border-emerald-400/30 bg-emerald-400/10";

function WhatIfPanel({
  mode,
  what,
  customerOptions,
}: {
  mode: "churn" | "clv";
  what: WhatIf;
  customerOptions: { id: string; label: string }[];
}) {
  const r = what.result;
  const moved = Object.keys(what.overrides).length > 0;
  const [idInput, setIdInput] = useState("");
  // Keep a searched customer visible in the dropdown even if it is not one of the quick picks.
  const options =
    what.customerId && !customerOptions.some((o) => o.id === what.customerId)
      ? [...customerOptions, { id: what.customerId, label: `${what.customerId} (searched)` }]
      : customerOptions;
  const notFound = what.isError && (what.error?.message.includes("404") ?? false);
  const accent = mode === "churn" ? "accent-primary" : "accent-cyan";
  const Icon = mode === "churn" ? Sliders : Calculator;

  return (
    <div className="lg:col-span-7 rounded-lg border border-border/60 bg-card p-5 space-y-5">
      <div className="flex items-center justify-between border-b border-border/40 pb-3">
        <div className="flex items-center gap-2">
          <Icon className={`h-4 w-4 ${mode === "churn" ? "text-primary" : "text-cyan"}`} />
          <h2 className="text-base font-semibold text-foreground">
            What-If Simulator · {mode === "churn" ? "Churn Risk" : "90-Day Value"}
          </h2>
        </div>
        <span className="text-xs font-mono text-muted-foreground">
          {what.isFetching ? "scoring…" : "production model"}
        </span>
      </div>

      <p className="text-xs text-muted-foreground">
        Start from a real customer and move an input: the production{" "}
        {mode === "churn" ? "logistic regression" : "LightGBM (Tweedie) model"} re-scores them.
        Inputs you don&apos;t move keep this customer&apos;s real values, so the change shows that
        input&apos;s effect alone.
      </p>

      <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
        <span className="text-muted-foreground">Customer:</span>
        <select
          value={what.customerId ?? ""}
          onChange={(e) => what.selectCustomer(e.target.value || undefined)}
          className="bg-secondary/40 border border-border rounded-md px-2 py-1 text-foreground focus:outline-none"
        >
          <option value="">Typical customer{r && !what.customerId ? ` (${r.customerId})` : ""}</option>
          {options.map((o) => (
            <option key={o.id} value={o.id}>
              {o.label}
            </option>
          ))}
        </select>
        {/* Any of the 4,324 scored customers, not just the quick picks: type an ID + Enter. */}
        <form
          onSubmit={(e) => {
            e.preventDefault(); // a form submit would otherwise reload the page
            const id = idInput.trim();
            if (id) what.selectCustomer(id);
          }}
          className="flex items-center gap-1"
        >
          <input
            value={idInput}
            onChange={(e) => setIdInput(e.target.value)}
            placeholder="any ID, e.g. 12347"
            inputMode="numeric"
            className="w-36 bg-secondary/40 border border-border rounded-md px-2 py-1 text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary"
          />
          <button
            type="submit"
            className="rounded-md border border-border px-2 py-1 text-muted-foreground hover:text-foreground"
          >
            Load
          </button>
        </form>
        {r && <span className="text-muted-foreground">segment: {r.segment}</span>}
        <button
          onClick={what.reset}
          disabled={!moved}
          className="ml-auto rounded-md border border-border px-2 py-1 text-muted-foreground enabled:hover:text-foreground disabled:opacity-40"
        >
          Reset to actual
        </button>
      </div>

      {what.isError && (
        <div className="text-xs text-risk font-mono">
          {notFound
            ? `Customer ${what.customerId} not found: use an ID from the Customers table (e.g. 12347).`
            : "Simulator unavailable: is the API running?"}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {(r?.drivers ?? []).map((d) => {
          // Show the local value immediately (no lag while dragging); the score follows the debounce.
          const v = what.overrides[d.key] ?? d.value;
          return (
            <div key={d.key} className="space-y-1.5">
              <div className="flex justify-between text-xs font-mono">
                <span className="text-muted-foreground">{d.label}:</span>
                <span className="text-foreground font-semibold">{fmtDriver(d.key, v)}</span>
              </div>
              <input
                type="range"
                min={d.min}
                max={d.max}
                step={d.step}
                value={v}
                onChange={(e) => what.setOverride(d.key, Number(e.target.value))}
                className={`w-full ${accent} h-1.5 bg-secondary rounded-lg cursor-pointer`}
              />
              <div className="flex justify-between text-[10px] text-muted-foreground font-mono">
                <span>{fmtDriver(d.key, d.min)}</span>
                <span>actual {fmtDriver(d.key, d.baselineValue)}</span>
                <span>{fmtDriver(d.key, d.max)}</span>
              </div>
            </div>
          );
        })}
      </div>

      {r && (
        <div className="p-4 rounded-lg bg-secondary/30 border border-border/80 flex flex-col md:flex-row items-center justify-between gap-4">
          {mode === "churn" ? (
            <div className="flex items-center gap-4">
              <div className={`text-2xl font-bold font-mono px-3 py-1.5 rounded-lg border ${riskTone(r.riskLevel)}`}>
                {(r.churnProbability * 100).toFixed(1)}%
              </div>
              <div className="text-xs font-mono">
                <div className="text-muted-foreground uppercase">
                  90-day churn probability · {r.riskLevel} risk
                </div>
                <div className="text-muted-foreground mt-0.5">
                  {signedPts(r.churnProbability - r.baselineChurnProbability)} vs actual (
                  {(r.baselineChurnProbability * 100).toFixed(1)}%)
                </div>
              </div>
            </div>
          ) : (
            <div>
              <div className="text-xs font-mono text-muted-foreground uppercase">
                Predicted spend, next 90 days
              </div>
              <div className="text-3xl font-bold font-mono text-cyan mt-1">{currency(r.predictedValue90d)}</div>
              <div className="text-xs text-muted-foreground font-mono mt-1">
                {signedMoney(r.predictedValue90d - r.baselinePredictedValue90d)} vs actual (
                {currency(r.baselinePredictedValue90d)}) · churn {(r.churnProbability * 100).toFixed(0)}%
              </div>
            </div>
          )}
          <div className="text-right">
            <div className="text-[11px] font-mono text-muted-foreground">Action playbook</div>
            <div className="text-xs font-medium text-foreground mt-0.5">
              {r.riskLevel === "High"
                ? "Win-back flow + incentive"
                : r.riskLevel === "Medium"
                  ? "Check-in + related new arrivals"
                  : "Standard loyalty engagement"}
            </div>
          </div>
        </div>
      )}

      {r?.extrapolated && (
        <div className="text-[11px] font-mono text-amber">
          An input is outside the 1st–99th percentile the model trained on: the score is an
          extrapolation, read it as a direction rather than a number.
        </div>
      )}
    </div>
  );
}

const signedPts = (d: number) => `${d >= 0 ? "+" : "−"}${Math.abs(d * 100).toFixed(1)} pts`;
const signedMoney = (d: number) => `${d >= 0 ? "+" : "−"}${currency(Math.abs(d))}`;
