import { useQuery } from "@tanstack/react-query";
import { createFileRoute } from "@tanstack/react-router";
import {
  Calendar,
  CheckCircle2,
  ChevronRight,
  Clock,
  Coins,
  Cpu,
  Info,
  Layers,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { compactCurrency, currency, number, percent } from "../lib/format";
import { qk } from "../lib/queries";

export const Route = createFileRoute("/sales")({
  component: SalesForecastingPage,
});

function SalesForecastingPage() {
  const [mounted, setMounted] = useState(false);
  const [horizon, setHorizon] = useState<7 | 30>(30);

  useEffect(() => {
    setMounted(true);
  }, []);

  const { data: sales = [] } = useQuery(qk.sales());
  const { data: forecast } = useQuery(qk.forecast(horizon));
  // The forecasting model card (algorithm + held-out metrics) replaces hardcoded marketing copy.
  const { data: models = [] } = useQuery(qk.models());
  const fcModel = models.find((m) => m.id === "forecasting");
  const fcMetric = (key: string) => fcModel?.metrics.find((m) => m.key === key)?.value;

  // Merge recent history (last 45 days) with forecast points for a seamless timeline
  const combinedChartData = useMemo(() => {
    const recentHistory = sales.slice(-45).map((s) => ({
      date: s.date,
      historical: s.revenue,
      forecast: null as number | null,
      lower: null as number | null,
      upper: null as number | null,
      orders: s.orders,
      isForecast: false,
    }));

    if (!forecast || !forecast.points.length) return recentHistory;

    // Bridge point: last historical point also has forecast starting value
    const lastHistory = recentHistory[recentHistory.length - 1];
    if (lastHistory) {
      lastHistory.forecast = lastHistory.historical;
      lastHistory.lower = lastHistory.historical;
      lastHistory.upper = lastHistory.historical;
    }

    const forecastPoints = forecast.points.map((p) => ({
      date: p.date,
      historical: null as number | null,
      forecast: p.predictedRevenue,
      lower: p.lower,
      upper: p.upper,
      orders: null as number | null,
      isForecast: true,
    }));

    return [...recentHistory, ...forecastPoints];
  }, [sales, forecast]);

  const historicalDailyAvg = sales.length
    ? sales.slice(-30).reduce((a, c) => a + c.revenue, 0) / 30
    : 0;

  const predictedDailyAvg = forecast
    ? forecast.totalPredictedRevenue / forecast.horizonDays
    : 0;

  return (
    <div className="space-y-6 pb-12">
      {/* Header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between border-b border-line pb-4">
        <div>
          <div className="flex items-center gap-2">
            <TrendingUp className="h-4 w-4 text-brand" />
            <span className="label-mono text-dim">
              PREDICTIVE ENGINE // TIME-SERIES ENSEMBLE
            </span>
          </div>
          <h1 className="mt-1 font-display text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
            Sales & Revenue Forecasting
          </h1>
          <p className="mt-1 text-xs text-muted-foreground font-mono">
            Daily revenue history with ARIMAX forecasts (weekday effects, 80% prediction intervals)
          </p>
        </div>

        {/* Forecast Horizon Switcher */}
        <div className="flex items-center gap-2">
          <span className="label-mono text-xs text-dim">HORIZON:</span>
          <div className="flex rounded-lg border border-line bg-panel p-1">
            <button
              onClick={() => setHorizon(7)}
              className={`rounded px-3 py-1 text-xs font-mono transition-colors ${
                horizon === 7
                  ? "bg-card2 text-brand font-bold shadow-sm"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              7-DAY SPRINT
            </button>
            <button
              onClick={() => setHorizon(30)}
              className={`rounded px-3 py-1 text-xs font-mono transition-colors ${
                horizon === 30
                  ? "bg-card2 text-brand font-bold shadow-sm"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              30-DAY OUTLOOK
            </button>
          </div>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="panel-card p-4 border-brand/30 bg-panel/70">
          <div className="flex items-center justify-between">
            <span className="label-mono text-brand">PROJECTED REVENUE</span>
            <Sparkles className="h-4 w-4 text-brand" />
          </div>
          <div className="mt-2 num text-2xl font-bold text-brand">
            {forecast ? compactCurrency(forecast.totalPredictedRevenue) : "£---"}
          </div>
          <div className="mt-1 text-[11px] font-mono text-dim">
            Expected gross over {horizon} days
          </div>
        </div>

        <div className="panel-card p-4">
          <span className="label-mono text-dim">INTERVAL LEVEL</span>
          <div className="mt-2 num text-2xl font-bold text-foreground">
            {forecast ? percent(forecast.confidence) : "--%"}
          </div>
          <div className="mt-1 text-[11px] font-mono text-dim">
            {/* Nominal level vs what the interval actually achieved on held-out data. */}
            {fcMetric("holdout_interval80_coverage") !== undefined
              ? `held-out coverage ${fcMetric("holdout_interval80_coverage")!.toFixed(0)}%`
              : "nominal prediction interval"}
          </div>
        </div>

        <div className="panel-card p-4">
          <span className="label-mono text-dim">PROJECTED RUN RATE</span>
          <div className="mt-2 num text-2xl font-bold text-foreground">
            {currency(predictedDailyAvg)}/day
          </div>
          <div className="mt-1 text-[11px] font-mono text-dim">
            Forecasted mean daily intake
          </div>
        </div>

        <div className="panel-card p-4">
          <span className="label-mono text-dim">PRIOR 30D DAILY AVG</span>
          <div className="mt-2 num text-2xl font-bold text-dim">
            {currency(historicalDailyAvg)}/day
          </div>
          <div className="mt-1 text-[11px] font-mono text-dim">
            Trailing empirical benchmark
          </div>
        </div>
      </div>

      {/* Historical + Forecast Chart */}
      <div className="panel-card p-4 sm:p-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between border-b border-line/60 pb-4">
          <div>
            <div className="flex items-center gap-2">
              <span className="label-mono text-brand">TRAJECTORY & CONFIDENCE BOUNDS</span>
              <span className="text-dim font-mono text-xs">// {horizon} DAYS FORWARD</span>
            </div>
            <h2 className="font-display text-lg font-semibold text-foreground">
              Empirical Sales (45d) + Predictive Horizon Forecast
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs font-mono">
            <div className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-cyan" />
              <span className="text-muted-foreground">Historical Revenue</span>
            </div>
            <div className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-brand" />
              <span className="text-brand font-semibold">Forecast Center</span>
            </div>
            <div className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-sm bg-brand/30 border border-brand/50" />
              <span className="text-dim">Confidence Band (Upper/Lower)</span>
            </div>
          </div>
        </div>

        <div className="mt-6 h-80 w-full">
          {mounted && combinedChartData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={combinedChartData} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                <defs>
                  <linearGradient id="forecastAreaGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="var(--brand)" stopOpacity={0.25} />
                    <stop offset="95%" stopColor="var(--brand)" stopOpacity={0.05} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" opacity={0.3} />
                <XAxis
                  dataKey="date"
                  tickFormatter={(val) => val.slice(5)}
                  stroke="var(--dim)"
                  tick={{ fontSize: 10, fontFamily: "var(--font-mono)" }}
                />
                <YAxis
                  tickFormatter={(val) => `£${(val / 1000).toFixed(0)}k`}
                  stroke="var(--dim)"
                  tick={{ fontSize: 10, fontFamily: "var(--font-mono)" }}
                />
                <Tooltip
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const d = payload[0].payload;
                      return (
                        <div className="rounded-lg border border-line bg-card p-3 font-mono text-xs shadow-xl">
                          <div className="font-bold text-foreground pb-1 border-b border-line flex items-center justify-between gap-3">
                            <span>{d.date}</span>
                            <span
                              className={`rounded px-1.5 py-0.2 text-[9px] ${
                                d.isForecast
                                  ? "bg-brand/20 text-brand"
                                  : "bg-cyan/20 text-cyan"
                              }`}
                            >
                              {d.isForecast ? "FORECAST" : "ACTUAL"}
                            </span>
                          </div>
                          <div className="mt-2 space-y-1">
                            {d.historical !== null && (
                              <div className="text-cyan">
                                Actual Sales: {currency(d.historical)}
                              </div>
                            )}
                            {d.forecast !== null && (
                              <div className="text-brand font-bold">
                                Predicted: {currency(d.forecast)}
                              </div>
                            )}
                            {d.upper !== null && d.lower !== null && (
                              <div className="text-dim text-[11px]">
                                Bounds: {currency(d.lower)} – {currency(d.upper)}
                              </div>
                            )}
                          </div>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="historical"
                  stroke="var(--cyan)"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="forecast"
                  stroke="var(--brand)"
                  strokeWidth={2.5}
                  strokeDasharray="4 4"
                  dot={false}
                />
                <Area
                  type="monotone"
                  dataKey="upper"
                  stroke="none"
                  fill="url(#forecastAreaGrad)"
                />
              </ComposedChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex h-full items-center justify-center font-mono text-xs text-dim">
              Loading forecast visualizer...
            </div>
          )}
        </div>
      </div>

      {/* Forecast Data Table & Model Specification */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Daily Breakdown Table (2 cols) */}
        <div className="panel-card p-4 sm:p-6 lg:col-span-2">
          <div className="flex items-center justify-between border-b border-line/60 pb-3">
            <div>
              <span className="label-mono text-brand">DAILY PREDICTION INTERVALS</span>
              <h3 className="font-display font-semibold text-base text-foreground">
                Next {horizon} Days Revenue Projections
              </h3>
            </div>
            <span className="text-xs font-mono text-dim">
              Generated: {forecast?.generatedAt}
            </span>
          </div>

          <div className="mt-4 max-h-72 overflow-y-auto overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="sticky top-0 bg-panel border-b border-line">
                <tr className="text-dim">
                  <th className="py-2.5 px-3">DATE</th>
                  <th className="py-2.5 px-3 text-right">PREDICTED REVENUE</th>
                  <th className="py-2.5 px-3 text-right">LOWER (80% PI)</th>
                  <th className="py-2.5 px-3 text-right">UPPER (80% PI)</th>
                  <th className="py-2.5 px-3 text-right">VARIANCE SPREAD</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line/40">
                {forecast?.points.map((p) => {
                  const spread = p.upper - p.lower;
                  return (
                    <tr key={p.date} className="hover:bg-panel/50">
                      <td className="py-2.5 px-3 font-semibold text-foreground">{p.date}</td>
                      <td className="py-2.5 px-3 text-right num font-bold text-brand">
                        {currency(p.predictedRevenue)}
                      </td>
                      <td className="py-2.5 px-3 text-right num text-dim">
                        {currency(p.lower)}
                      </td>
                      <td className="py-2.5 px-3 text-right num text-dim">
                        {currency(p.upper)}
                      </td>
                      <td className="py-2.5 px-3 text-right num text-muted-foreground">
                        ±{currency(spread / 2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Model Spec & Architecture Box */}
        <div className="panel-card p-4 sm:p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2 border-b border-line/60 pb-3">
              <Cpu className="h-4 w-4 text-cyan" />
              <h3 className="font-display font-semibold text-base text-foreground">
                Model Architecture
              </h3>
            </div>

            <div className="mt-4 space-y-3 text-xs font-mono">
              <div className="rounded-lg border border-line bg-panel/70 p-3">
                <div className="text-dim text-[10px]">TIME SERIES PIPELINE</div>
                <div className="text-foreground font-bold mt-1">
                  {fcModel?.algorithm ?? "ARIMAX on log revenue + weekday dummies"}
                </div>
                <p className="text-muted-foreground text-[11px] mt-1 leading-relaxed">
                  Weekday effects as regressors; Saturdays and the Christmas shutdown are structural
                  zeros (the shop is closed), so they are forecast as £0 rather than modelled.
                </p>
              </div>

              <div className="rounded-lg border border-line bg-panel/70 p-3">
                <div className="text-dim text-[10px]">ERROR METRICS (HELD-OUT TEST)</div>
                <div className="mt-1 grid grid-cols-2 gap-2 text-foreground font-bold">
                  <div>
                    {/* WAPE, not MAPE: daily revenue has £0 days, where MAPE divides by zero. */}
                    <span className="text-dim text-[10px] block">WAPE (30-DAY):</span>
                    <span>
                      {fcMetric("holdout_wape_30d") !== undefined
                        ? `${fcMetric("holdout_wape_30d")!.toFixed(1)}%`
                        : "--"}
                    </span>
                  </div>
                  <div>
                    <span className="text-dim text-[10px] block">80% PI COVERAGE:</span>
                    <span>
                      {fcMetric("holdout_interval80_coverage") !== undefined
                        ? `${fcMetric("holdout_interval80_coverage")!.toFixed(0)}%`
                        : "--"}
                    </span>
                  </div>
                </div>
              </div>

              <div className="rounded-lg border border-line bg-panel/70 p-3">
                <div className="text-dim text-[10px]">UNCERTAINTY ESTIMATION</div>
                <div className="text-foreground font-semibold mt-1">Empirical backtest errors</div>
                <p className="text-muted-foreground text-[11px] mt-1">
                  Bounds = point forecast × the 10th / 90th percentile of past log forecast errors at
                  the same horizon (rolling-origin backtest), giving an 80% interval.
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
