import { useQuery } from "@tanstack/react-query";
import { createFileRoute, Link } from "@tanstack/react-router";
import {
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  ChevronRight,
  Clock,
  Coins,
  Globe,
  Layers,
  Package,
  ShoppingBag,
  Sparkles,
  TrendingUp,
  Users,
} from "lucide-react";
import { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { compactCurrency, currency, number, percent, signedPercent } from "../lib/format";
import { qk } from "../lib/queries";

export const Route = createFileRoute("/")({
  component: OverviewPage,
});

function OverviewPage() {
  const [mounted, setMounted] = useState(false);
  const [timeRange, setTimeRange] = useState<"30d" | "90d" | "180d">("90d");

  useEffect(() => {
    setMounted(true);
  }, []);

  // One range drives BOTH the KPI cards and the chart. Before, only the chart used it: the cards
  // showed all-time totals next to a "vs prior period" that was secretly the last 30 days.
  const daysSlice = timeRange === "30d" ? 30 : timeRange === "90d" ? 90 : 180;
  const windowLabel = `${daysSlice}D`;

  const { data: kpis } = useQuery(qk.kpis(daysSlice));
  const { data: sales } = useQuery(qk.sales());
  const { data: insights } = useQuery(qk.insights());
  const { data: segments } = useQuery(qk.segments());
  // Sales aggregates follow the range; segments / risk below are model outputs AS OF the scoring
  // date (a customer's churn probability is a state on a date, not a sum over a period).
  const { data: products } = useQuery(qk.products(daysSlice));
  const { data: countries } = useQuery(qk.countries(daysSlice));
  const { data: risk } = useQuery(qk.risk());

  const filteredSales = sales?.slice(-daysSlice) ?? [];

  const topProducts = products?.slice(0, 5) ?? [];
  const topCountries = countries?.slice(0, 5) ?? [];

  return (
    <div className="space-y-6 pb-12">
      {/* Console Header Bar */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between border-b border-line pb-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-brand animate-pulse" />
            <span className="label-mono text-dim">EXECUTIVE DASHBOARD // REAL-TIME ANALYTICS</span>
          </div>
          <h1 className="mt-1 font-display text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
            Retail Intelligence Overview
          </h1>
          <p className="mt-1 text-xs text-muted-foreground font-mono">
            Transaction telemetry derived from UCI Online Retail dataset (541k+ transactions)
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex rounded-lg border border-line bg-panel p-1">
            {(["30d", "90d", "180d"] as const).map((r) => (
              <button
                key={r}
                onClick={() => setTimeRange(r)}
                className={`rounded px-2.5 py-1 text-xs font-mono transition-colors ${
                  timeRange === r
                    ? "bg-card2 text-brand font-semibold shadow-sm"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                {r.toUpperCase()}
              </button>
            ))}
          </div>

          <Link
            to="/sales"
            className="flex items-center gap-1.5 rounded-lg border border-brand/30 bg-brand/10 px-3 py-1.5 text-xs font-mono text-brand hover:bg-brand/20 transition-colors"
          >
            <span>FORECAST MODEL</span>
            <ChevronRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      </div>

      {/* KPI Instrument Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {/* Total Revenue */}
        <div className="panel-card p-4 transition-all hover:border-brand/40">
          <div className="flex items-center justify-between">
            <span className="label-mono text-dim">REVENUE · LAST {windowLabel}</span>
            <div className="rounded-md bg-panel p-1.5 text-brand">
              <Coins className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3">
            <div className="num text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
              {kpis ? compactCurrency(kpis.totalRevenue) : "£---"}
            </div>
            <div className="mt-1 flex items-center gap-1.5 font-mono text-xs">
              <span
                className={`inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 font-semibold ${
                  (kpis?.revenueChangePct ?? 0) >= 0
                    ? "bg-brand/15 text-brand"
                    : "bg-risk/15 text-risk"
                }`}
              >
                {(kpis?.revenueChangePct ?? 0) >= 0 ? (
                  <ArrowUpRight className="h-3 w-3" />
                ) : (
                  <ArrowDownRight className="h-3 w-3" />
                )}
                {kpis ? signedPercent(kpis.revenueChangePct) : "--"}
              </span>
              <span className="text-dim">vs prior {windowLabel}</span>
            </div>
          </div>
        </div>

        {/* Total Orders */}
        <div className="panel-card p-4 transition-all hover:border-cyan/40">
          <div className="flex items-center justify-between">
            <span className="label-mono text-dim">ORDERS · LAST {windowLabel}</span>
            <div className="rounded-md bg-panel p-1.5 text-cyan">
              <ShoppingBag className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3">
            <div className="num text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
              {kpis ? number(kpis.totalOrders) : "---"}
            </div>
            <div className="mt-1 flex items-center gap-1.5 font-mono text-xs">
              <span
                className={`inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 font-semibold ${
                  (kpis?.ordersChangePct ?? 0) >= 0
                    ? "bg-cyan/15 text-cyan"
                    : "bg-risk/15 text-risk"
                }`}
              >
                {(kpis?.ordersChangePct ?? 0) >= 0 ? (
                  <ArrowUpRight className="h-3 w-3" />
                ) : (
                  <ArrowDownRight className="h-3 w-3" />
                )}
                {kpis ? signedPercent(kpis.ordersChangePct) : "--"}
              </span>
              <span className="text-dim">vs prior {windowLabel}</span>
            </div>
          </div>
        </div>

        {/* Total Customers */}
        <div className="panel-card p-4 transition-all hover:border-violet/40">
          <div className="flex items-center justify-between">
            <span className="label-mono text-dim">ACTIVE CUSTOMERS · {windowLabel}</span>
            <div className="rounded-md bg-panel p-1.5 text-violet">
              <Users className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3">
            <div className="num text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
              {kpis ? number(kpis.totalCustomers) : "---"}
            </div>
            <div className="mt-1 flex items-center gap-1.5 font-mono text-xs">
              <span
                className={`inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 font-semibold ${
                  (kpis?.customersChangePct ?? 0) >= 0
                    ? "bg-violet/15 text-violet"
                    : "bg-risk/15 text-risk"
                }`}
              >
                {(kpis?.customersChangePct ?? 0) >= 0 ? (
                  <ArrowUpRight className="h-3 w-3" />
                ) : (
                  <ArrowDownRight className="h-3 w-3" />
                )}
                {kpis ? signedPercent(kpis.customersChangePct) : "--"}
              </span>
              <span className="text-dim">vs prior {windowLabel}</span>
            </div>
          </div>
        </div>

        {/* Average Order Value */}
        <div className="panel-card p-4 transition-all hover:border-amber/40">
          <div className="flex items-center justify-between">
            <span className="label-mono text-dim">AVG ORDER VALUE · {windowLabel}</span>
            <div className="rounded-md bg-panel p-1.5 text-amber">
              <TrendingUp className="h-4 w-4" />
            </div>
          </div>
          <div className="mt-3">
            <div className="num text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
              {kpis ? currency(kpis.avgOrderValue, 2) : "£---"}
            </div>
            <div className="mt-1 flex items-center gap-1.5 font-mono text-xs">
              <span
                className={`inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 font-semibold ${
                  (kpis?.aovChangePct ?? 0) >= 0
                    ? "bg-amber/15 text-amber"
                    : "bg-risk/15 text-risk"
                }`}
              >
                {(kpis?.aovChangePct ?? 0) >= 0 ? (
                  <ArrowUpRight className="h-3 w-3" />
                ) : (
                  <ArrowDownRight className="h-3 w-3" />
                )}
                {kpis ? signedPercent(kpis.aovChangePct) : "--"}
              </span>
              <span className="text-dim">vs prior {windowLabel}</span>
            </div>
          </div>
        </div>
      </div>

      {/* AI Business Insights Panel */}
      {insights && insights.length > 0 && (
        <div className="panel-card p-4 sm:p-5 bg-card/60">
          <div className="flex items-center justify-between border-b border-line/60 pb-3">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-brand" />
              <span className="font-display font-semibold text-sm text-foreground">
                Actionable AI Business Signals
              </span>
            </div>
            <span className="label-mono text-[10px] text-brand">ML INFERENCE ENGINE</span>
          </div>

          <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-3">
            {insights.map((insight, idx) => (
              <div
                key={idx}
                className="flex items-start gap-3 rounded-lg border border-line/70 bg-panel/70 p-3"
              >
                <span
                  className={`mt-0.5 shrink-0 rounded px-1.5 py-0.5 font-mono text-[9px] font-bold uppercase tracking-wider ${
                    insight.kind === "Opportunity"
                      ? "bg-brand/15 text-brand border border-brand/30"
                      : insight.kind === "Risk"
                      ? "bg-risk/15 text-risk border border-risk/30"
                      : "bg-amber/15 text-amber border border-amber/30"
                  }`}
                >
                  {insight.kind}
                </span>
                <p className="text-xs text-muted-foreground leading-relaxed">
                  {insight.text}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Revenue & Sales Trajectory Chart */}
      <div className="panel-card p-4 sm:p-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between border-b border-line/60 pb-4">
          <div>
            <div className="flex items-center gap-2">
              <span className="label-mono text-brand">TREND ANALYSIS</span>
              <span className="text-dim font-mono text-xs">// {timeRange.toUpperCase()}</span>
            </div>
            <h2 className="font-display text-lg font-semibold text-foreground">
              Revenue & Order Volume Trajectory
            </h2>
          </div>
          <div className="flex items-center gap-4 text-xs font-mono">
            <div className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-brand" />
              <span className="text-muted-foreground">Daily Revenue (£)</span>
            </div>
            <div className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-cyan opacity-80" />
              <span className="text-muted-foreground">Orders Count</span>
            </div>
          </div>
        </div>

        <div className="mt-6 h-72 w-full">
          {mounted && filteredSales.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={filteredSales} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                <defs>
                  <linearGradient id="revenueGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="var(--brand)" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="var(--brand)" stopOpacity={0.0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" opacity={0.4} />
                <XAxis
                  dataKey="date"
                  tickFormatter={(val) => val.slice(5)}
                  stroke="var(--dim)"
                  tick={{ fontSize: 11, fontFamily: "var(--font-mono)" }}
                  axisLine={{ stroke: "var(--line)" }}
                />
                <YAxis
                  yAxisId="left"
                  tickFormatter={(val) => `£${(val / 1000).toFixed(0)}k`}
                  stroke="var(--dim)"
                  tick={{ fontSize: 11, fontFamily: "var(--font-mono)" }}
                  axisLine={{ stroke: "var(--line)" }}
                />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  tickFormatter={(val) => `${val}`}
                  stroke="var(--dim)"
                  tick={{ fontSize: 11, fontFamily: "var(--font-mono)" }}
                  axisLine={{ stroke: "var(--line)" }}
                />
                <Tooltip
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const data = payload[0].payload;
                      return (
                        <div className="rounded-lg border border-line bg-card p-3 shadow-xl font-mono text-xs">
                          <div className="text-muted-foreground font-semibold pb-1 border-b border-line">
                            {data.date}
                          </div>
                          <div className="mt-2 space-y-1">
                            <div className="flex items-center justify-between gap-4 text-brand">
                              <span>Revenue:</span>
                              <span className="font-bold">{currency(data.revenue)}</span>
                            </div>
                            <div className="flex items-center justify-between gap-4 text-cyan">
                              <span>Orders:</span>
                              <span className="font-bold">{number(data.orders)}</span>
                            </div>
                            <div className="flex items-center justify-between gap-4 text-dim">
                              <span>AOV:</span>
                              <span>{currency(data.avgOrderValue, 2)}</span>
                            </div>
                          </div>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Area
                  yAxisId="left"
                  type="monotone"
                  dataKey="revenue"
                  stroke="var(--brand)"
                  strokeWidth={2}
                  fillOpacity={1}
                  fill="url(#revenueGrad)"
                />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex h-full items-center justify-center text-xs font-mono text-dim">
              Loading telemetry chart...
            </div>
          )}
        </div>
      </div>

      {/* Two-Column Midsection: Segments & Geo Analytics */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Customer Segments Share */}
        <div className="panel-card p-4 sm:p-5">
          <div className="flex items-center justify-between border-b border-line/60 pb-3">
            <div>
              <span className="label-mono text-violet">RFM BEHAVIORAL COHORTS</span>
              <h3 className="font-display font-semibold text-base text-foreground">
                Customer Segmentation Breakdown
              </h3>
              <span className="text-[10px] font-mono text-dim">
                Model snapshot as of 2011-12-10 · not affected by the range
              </span>
            </div>
            <Link
              to="/segmentation"
              className="text-xs font-mono text-brand hover:underline flex items-center gap-1"
            >
              <span>Explore clusters</span>
              <ChevronRight className="h-3 w-3" />
            </Link>
          </div>

          <div className="mt-4 space-y-3">
            {segments?.map((seg) => (
              <div key={seg.id} className="rounded-lg border border-line/70 bg-panel/60 p-3">
                <div className="flex items-center justify-between text-xs">
                  <div className="flex items-center gap-2">
                    <span
                      className={`h-2.5 w-2.5 rounded-sm ${
                        seg.name === "Champions"
                          ? "bg-brand"
                          : seg.name === "Loyal Customers"
                          ? "bg-cyan"
                          : seg.name === "Potential Loyalists"
                          ? "bg-violet"
                          : seg.name === "New Customers"
                          ? "bg-amber"
                          : "bg-risk"
                      }`}
                    />
                    <span className="font-medium text-foreground">{seg.name}</span>
                  </div>
                  <div className="flex items-center gap-3 font-mono">
                    <span className="text-muted-foreground">{number(seg.customerCount)} clients</span>
                    <span className="text-foreground font-semibold">{percent(seg.share)}</span>
                  </div>
                </div>

                <div className="mt-2 h-1.5 w-full rounded-full bg-card">
                  <div
                    className={`h-1.5 rounded-full ${
                      seg.name === "Champions"
                        ? "bg-brand"
                        : seg.name === "Loyal Customers"
                        ? "bg-cyan"
                        : seg.name === "Potential Loyalists"
                        ? "bg-violet"
                        : seg.name === "New Customers"
                        ? "bg-amber"
                        : "bg-risk"
                    }`}
                    style={{ width: `${seg.share * 100}%` }}
                  />
                </div>

                <div className="mt-2 flex items-center justify-between text-[11px] font-mono text-dim">
                  <span>Avg Spend: {currency(seg.avgRevenue)}</span>
                  <span>Avg Recency: {seg.avgRecencyDays.toFixed(2)}d</span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Geographic Revenue Distribution */}
        <div className="panel-card p-4 sm:p-5">
          <div className="flex items-center justify-between border-b border-line/60 pb-3">
            <div>
              <span className="label-mono text-cyan">GLOBAL DISTRIBUTION</span>
              <h3 className="font-display font-semibold text-base text-foreground">
                Revenue by Market · Last {windowLabel}
              </h3>
            </div>
            <Globe className="h-4 w-4 text-cyan" />
          </div>

          <div className="mt-4">
            <div className="h-56 w-full">
              {mounted && topCountries.length > 0 ? (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={topCountries}
                    layout="vertical"
                    margin={{ top: 5, right: 30, left: 20, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" opacity={0.3} horizontal={false} />
                    <XAxis
                      type="number"
                      tickFormatter={(val) => `£${(val / 1000).toFixed(0)}k`}
                      stroke="var(--dim)"
                      tick={{ fontSize: 10, fontFamily: "var(--font-mono)" }}
                    />
                    <YAxis
                      dataKey="code"
                      type="category"
                      stroke="var(--dim)"
                      tick={{ fontSize: 11, fontFamily: "var(--font-mono)" }}
                    />
                    <Tooltip
                      content={({ active, payload }) => {
                        if (active && payload && payload.length) {
                          const item = payload[0].payload;
                          return (
                            <div className="rounded-lg border border-line bg-card p-2.5 font-mono text-xs shadow-lg">
                              <div className="font-bold text-foreground">{item.country}</div>
                              <div className="text-cyan mt-1">
                                Revenue: {currency(item.revenue)}
                              </div>
                            </div>
                          );
                        }
                        return null;
                      }}
                    />
                    <Bar dataKey="revenue" fill="var(--cyan)" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              ) : (
                <div className="flex h-full items-center justify-center text-xs font-mono text-dim">
                  Loading geographic data...
                </div>
              )}
            </div>

            {/* Churn Risk Split Pill */}
            <div className="mt-4 rounded-lg border border-line bg-panel p-3">
              <div className="flex items-center justify-between text-xs font-mono text-dim pb-2 border-b border-line/40">
                <span className="label-mono">CUSTOMER CHURN RISK EXPOSURE · AS OF 2011-12-10</span>
                <Link to="/predictions" className="text-brand hover:underline">
                  View predictions
                </Link>
              </div>
              <div className="mt-2.5 grid grid-cols-3 gap-2 text-center">
                {risk?.map((r) => (
                  <div key={r.level} className="rounded bg-card/60 p-2 border border-line/50">
                    <div
                      className={`text-xs font-bold font-mono ${
                        r.level === "High"
                          ? "text-risk"
                          : r.level === "Medium"
                          ? "text-amber"
                          : "text-brand"
                      }`}
                    >
                      {r.level.toUpperCase()}
                    </div>
                    <div className="mt-1 num text-sm font-semibold text-foreground">
                      {percent(r.share)}
                    </div>
                    <div className="text-[10px] text-dim font-mono">{r.count} accounts</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Top Performing Products Section */}
      <div className="panel-card p-4 sm:p-6">
        <div className="flex items-center justify-between border-b border-line/60 pb-4">
          <div>
            <span className="label-mono text-amber">PRODUCT INTELLIGENCE</span>
            <h3 className="font-display font-semibold text-lg text-foreground">
              Top Products by Revenue · Last {windowLabel}
            </h3>
          </div>
          <Link
            to="/products"
            className="flex items-center gap-1 text-xs font-mono text-brand hover:underline"
          >
            <span>Complete catalog</span>
            <ChevronRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead>
              <tr className="border-b border-line text-dim">
                <th className="pb-3 font-semibold">SKU / CODE</th>
                <th className="pb-3 font-semibold">DESCRIPTION</th>
                <th className="pb-3 font-semibold">CATEGORY</th>
                <th className="pb-3 text-right font-semibold">UNIT PRICE</th>
                <th className="pb-3 text-right font-semibold">QTY SOLD</th>
                <th className="pb-3 text-right font-semibold">REVENUE</th>
                <th className="pb-3 text-right font-semibold">VS PRIOR {windowLabel}</th>
                <th className="pb-3 text-right font-semibold">ACTION</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line/40">
              {topProducts.map((p) => (
                <tr key={p.id} className="hover:bg-panel/60 transition-colors">
                  <td className="py-3 text-dim font-mono">{p.stockCode}</td>
                  <td className="py-3 font-medium text-foreground max-w-xs truncate">
                    {p.description}
                  </td>
                  <td className="py-3">
                    <span className="rounded bg-card px-2 py-0.5 text-[10px] text-muted-foreground border border-line">
                      {p.category}
                    </span>
                  </td>
                  <td className="py-3 text-right num text-foreground">
                    {currency(p.unitPrice, 2)}
                  </td>
                  <td className="py-3 text-right num text-foreground">
                    {number(p.quantitySold)}
                  </td>
                  <td className="py-3 text-right num font-semibold text-brand">
                    {currency(p.revenue)}
                  </td>
                  <td className="py-3 text-right">
                    <span
                      className={`inline-flex items-center rounded px-1.5 py-0.5 text-[11px] font-semibold ${
                        p.trendPct >= 0
                          ? "bg-brand/15 text-brand"
                          : "bg-risk/15 text-risk"
                      }`}
                    >
                      {p.trendPct >= 0 ? "+" : ""}
                      {p.trendPct}%
                    </span>
                  </td>
                  <td className="py-3 text-right">
                    <Link
                      to="/products/$id"
                      params={{ id: p.id }}
                      className="inline-flex items-center gap-1 rounded bg-card px-2 py-1 text-[11px] text-foreground hover:bg-card2 hover:text-brand border border-line transition-colors"
                    >
                      <span>Inspect</span>
                      <ChevronRight className="h-3 w-3" />
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
