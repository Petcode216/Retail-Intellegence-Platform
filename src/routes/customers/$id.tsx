import { useQuery } from "@tanstack/react-query";
import { createFileRoute, Link } from "@tanstack/react-router";
import {
  AlertTriangle,
  ArrowLeft,
  Calendar,
  ChevronRight,
  Clock,
  Coins,
  CreditCard,
  FileText,
  Package,
  ShieldAlert,
  Sparkles,
  TrendingUp,
  User,
} from "lucide-react";
import { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { compactCurrency, currency, number, percent } from "../../lib/format";
import { qk } from "../../lib/queries";

export const Route = createFileRoute("/customers/$id")({
  component: CustomerDetailPage,
});

function CustomerDetailPage() {
  const { id } = Route.useParams();
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
  }, []);

  const { data: customer, isLoading } = useQuery(qk.customer(id));

  if (isLoading) {
    return (
      <div className="flex h-64 items-center justify-center font-mono text-sm text-dim">
        Loading customer intelligence profile...
      </div>
    );
  }

  if (!customer) {
    return (
      <div className="panel-card p-8 text-center font-mono">
        <h2 className="text-lg font-bold text-foreground">Customer Not Found</h2>
        <p className="mt-2 text-xs text-muted-foreground">
          Identifier #{id} does not exist in the transactional dataset.
        </p>
        <div className="mt-4">
          <Link
            to="/customers"
            className="inline-flex items-center gap-1.5 rounded-md bg-brand px-3 py-1.5 text-xs font-bold text-ink"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>Return to Directory</span>
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6 pb-12">
      {/* Back button and profile header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between border-b border-line pb-4">
        <div>
          <Link
            to="/customers"
            className="inline-flex items-center gap-1.5 text-xs font-mono text-dim hover:text-brand transition-colors mb-2"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>BACK TO CUSTOMERS</span>
          </Link>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="font-display text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
              Customer #{customer.id}
            </h1>
            <span
              className={`rounded px-2.5 py-0.5 text-xs font-mono font-bold border ${
                customer.segment === "Champions"
                  ? "bg-brand/15 text-brand border-brand/40"
                  : customer.segment === "Loyal Customers"
                  ? "bg-cyan/15 text-cyan border-cyan/40"
                  : customer.segment === "Potential Loyalists"
                  ? "bg-violet/15 text-violet border-violet/40"
                  : customer.segment === "New Customers"
                  ? "bg-amber/15 text-amber border-amber/40"
                  : "bg-risk/15 text-risk border-risk/40"
              }`}
            >
              {customer.segment}
            </span>
            <span className="rounded bg-panel px-2.5 py-0.5 text-xs font-mono text-dim border border-line">
              {customer.country}
            </span>
          </div>
          <p className="mt-1 text-xs text-muted-foreground font-mono">
            Active since {customer.firstPurchase} • Last transacted {customer.lastPurchase} (
            {customer.recencyDays} days ago)
          </p>
        </div>

        {/* Churn Risk Badge */}
        <div className="rounded-xl border border-line bg-panel p-3 min-w-[200px]">
          <div className="flex items-center justify-between text-xs font-mono">
            <span className="text-dim">CHURN RISK</span>
            <span
              className={`font-bold ${
                customer.riskLevel === "High"
                  ? "text-risk"
                  : customer.riskLevel === "Medium"
                  ? "text-amber"
                  : "text-brand"
              }`}
            >
              {customer.riskLevel.toUpperCase()}
            </span>
          </div>
          <div className="mt-1 flex items-center justify-between">
            <span className="num text-xl font-bold text-foreground">
              {percent(customer.churnProbability)}
            </span>
            <span className="text-[10px] font-mono text-dim">probability</span>
          </div>
          <div className="mt-2 h-1.5 w-full rounded-full bg-ink">
            <div
              className={`h-1.5 rounded-full ${
                customer.riskLevel === "High"
                  ? "bg-risk"
                  : customer.riskLevel === "Medium"
                  ? "bg-amber"
                  : "bg-brand"
              }`}
              style={{ width: `${customer.churnProbability * 100}%` }}
            />
          </div>
        </div>
      </div>

      {/* KPI Cards for Customer Profile */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="panel-card p-4">
          <span className="label-mono text-dim">LIFETIME MONETARY VALUE</span>
          <div className="mt-2 num text-2xl font-bold text-foreground">
            {currency(customer.monetary)}
          </div>
          <div className="mt-1 text-[11px] font-mono text-dim">
            Total lifetime gross revenue
          </div>
        </div>

        <div className="panel-card p-4">
          <span className="label-mono text-dim">TOTAL TRANSACTIONS</span>
          <div className="mt-2 num text-2xl font-bold text-foreground">
            {customer.frequency} orders
          </div>
          <div className="mt-1 text-[11px] font-mono text-dim">
            {number(customer.totalProducts)} distinct products
          </div>
        </div>

        <div className="panel-card p-4">
          <span className="label-mono text-dim">AVERAGE ORDER VALUE</span>
          <div className="mt-2 num text-2xl font-bold text-foreground">
            {currency(customer.avgOrderValue, 2)}
          </div>
          <div className="mt-1 text-[11px] font-mono text-dim">
            Average basket expenditure
          </div>
        </div>

        <div className="panel-card p-4 border-brand/30 bg-panel/70">
          <div className="flex items-center justify-between">
            <span className="label-mono text-brand">90-DAY PREDICTED CLV</span>
            <Sparkles className="h-4 w-4 text-brand" />
          </div>
          <div className="mt-2 num text-2xl font-bold text-brand">
            {currency(customer.predictedValue90d)}
          </div>
          <div className="mt-1 text-[11px] font-mono text-dim">
            LightGBM regression forecast
          </div>
        </div>
      </div>

      {/* Spend Timeline & Behavioral Summary */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Timeline Chart (2 cols) */}
        <div className="panel-card p-4 sm:p-6 lg:col-span-2">
          <div className="flex items-center justify-between border-b border-line/60 pb-3">
            <div>
              <span className="label-mono text-brand">ANNUAL TIMELINE</span>
              <h3 className="font-display font-semibold text-base text-foreground">
                Monthly Spend
              </h3>
            </div>
            <div className="text-xs font-mono text-dim">Hover a month for its order count</div>
          </div>

          <div className="mt-6 h-64 w-full">
            {mounted && customer.timeline ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={customer.timeline}>
                  <defs>
                    <linearGradient id="custSpendGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="var(--brand)" stopOpacity={0.3} />
                      <stop offset="95%" stopColor="var(--brand)" stopOpacity={0.0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" opacity={0.3} />
                  <XAxis
                    dataKey="month"
                    stroke="var(--dim)"
                    tick={{ fontSize: 10, fontFamily: "var(--font-mono)" }}
                  />
                  <YAxis
                    tickFormatter={(val: number) => compactCurrency(val)}
                    stroke="var(--dim)"
                    tick={{ fontSize: 10, fontFamily: "var(--font-mono)" }}
                  />
                  <Tooltip
                    content={({ active, payload }) => {
                      if (active && payload && payload.length) {
                        const d = payload[0].payload;
                        return (
                          <div className="rounded-lg border border-line bg-card p-2.5 font-mono text-xs shadow-xl">
                            <div className="font-bold text-foreground">{d.month}</div>
                            <div className="mt-1 text-brand">Spend: {currency(d.spend)}</div>
                            <div className="text-dim">Orders: {d.orders}</div>
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="spend"
                    stroke="var(--brand)"
                    strokeWidth={2}
                    fill="url(#custSpendGrad)"
                  />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex h-full items-center justify-center font-mono text-xs text-dim">
                Loading cadence chart...
              </div>
            )}
          </div>
        </div>

        {/* AI Behavior & Churn Risk Weights */}
        <div className="panel-card p-4 sm:p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2 border-b border-line/60 pb-3">
              <Sparkles className="h-4 w-4 text-violet" />
              <h3 className="font-display font-semibold text-base text-foreground">
                Behavioral Diagnostics
              </h3>
            </div>

            <div className="mt-4 space-y-2.5">
              {customer.behavior.map((b, idx) => (
                <div
                  key={idx}
                  className="rounded-lg border border-line/60 bg-panel/60 p-2.5 text-xs text-muted-foreground leading-relaxed"
                >
                  {b}
                </div>
              ))}
            </div>

            <div className="mt-5 border-t border-line/60 pt-4">
              <span className="label-mono text-risk">WHAT RAISES RISK (VS AVERAGE CUSTOMER)</span>
              {customer.riskFactors.length === 0 ? (
                <p className="mt-3 text-xs text-dim">
                  Nothing pushes this customer's churn risk above the average customer's.
                </p>
              ) : (
                <>
                  {customer.riskLevel === "Low" && (
                    <p className="mt-2 text-[11px] text-dim">
                      Overall risk is low; these are small upward pushes.
                    </p>
                  )}
                  <div className="mt-3 space-y-2.5">
                    {(() => {
                      // Bars are relative to this customer's largest factor (weights are log-odds,
                      // not shares, so `weight * 100%` overflowed the card for weights > 1).
                      const top = Math.max(...customer.riskFactors.map((f) => f.weight));
                      return customer.riskFactors.map((f, idx) => (
                        <div key={idx} className="space-y-1">
                          <div className="text-xs font-mono text-foreground">{f.label}</div>
                          <div className="text-[11px] text-dim leading-snug">{f.note}</div>
                          <div className="h-1.5 w-full rounded-full bg-panel">
                            <div
                              className="h-1.5 rounded-full bg-risk"
                              style={{ width: `${Math.min(100, (f.weight / top) * 100)}%` }}
                            />
                          </div>
                        </div>
                      ));
                    })()}
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Two Columns: Recent Invoices & Tailored Product Recommendations */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Recent Invoices Table */}
        <div className="panel-card p-4 sm:p-6">
          <div className="flex items-center justify-between border-b border-line/60 pb-3">
            <div>
              <span className="label-mono text-cyan">INVOICE LOG</span>
              <h3 className="font-display font-semibold text-base text-foreground">
                Recent Purchase Transactions
              </h3>
            </div>
            <FileText className="h-4 w-4 text-cyan" />
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead>
                <tr className="border-b border-line text-dim">
                  <th className="pb-2 pr-3">INVOICE</th>
                  <th className="pb-2 pr-3">DATE</th>
                  <th className="pb-2 px-3 text-right">ITEMS</th>
                  <th className="pb-2 px-3 text-right">AMOUNT</th>
                  <th className="pb-2 pl-3">LEAD PRODUCT</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line/40">
                {customer.orders.map((ord) => (
                  <tr key={ord.invoiceNo} className="hover:bg-panel/50">
                    <td className="py-2.5 pr-3 font-bold text-foreground">#{ord.invoiceNo}</td>
                    <td className="py-2.5 pr-3 text-dim whitespace-nowrap">{ord.date}</td>
                    <td className="py-2.5 px-3 text-right num text-foreground">{ord.items}</td>
                    <td className="py-2.5 px-3 text-right num font-semibold text-brand">
                      {currency(ord.amount)}
                    </td>
                    <td className="py-2.5 pl-3 text-muted-foreground truncate max-w-[150px]">
                      {ord.topProduct}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Personalized Product Recommendations */}
        <div className="panel-card p-4 sm:p-6">
          <div className="flex items-center justify-between border-b border-line/60 pb-3">
            <div>
              <span className="label-mono text-brand">RECOMMENDER ENGINE</span>
              <h3 className="font-display font-semibold text-base text-foreground">
                Recommended For Customer #{customer.id}
              </h3>
            </div>
            <Sparkles className="h-4 w-4 text-brand" />
          </div>

          <div className="mt-4 space-y-3">
            {customer.recommendations.map((rec) => (
              <div
                key={rec.productId}
                className="flex items-center justify-between rounded-lg border border-line bg-panel/60 p-3 hover:border-brand/40 transition-colors"
              >
                <div className="min-w-0 pr-3">
                  <div className="flex items-center gap-2">
                    <span className="rounded bg-card px-1.5 py-0.5 text-[10px] font-mono text-dim">
                      {rec.productId}
                    </span>
                    <h4 className="text-xs font-semibold text-foreground truncate">
                      {rec.productDescription}
                    </h4>
                  </div>
                  <div className="mt-1 flex items-center gap-2 text-[11px] font-mono text-dim">
                    <span title="Sum of cosine similarities to this customer's past products; compare within this list only">
                      Item-CF score:
                    </span>
                    <span className="text-brand font-bold">{rec.score.toFixed(2)}</span>
                  </div>
                </div>

                <Link
                  to="/products/$id"
                  params={{ id: rec.productId }}
                  className="shrink-0 inline-flex items-center gap-1 rounded bg-card px-2.5 py-1 text-xs font-mono text-foreground hover:bg-card2 hover:text-brand border border-line transition-colors"
                >
                  <span>SKU</span>
                  <ChevronRight className="h-3 w-3" />
                </Link>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
