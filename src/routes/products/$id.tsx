import { useQuery } from "@tanstack/react-query";
import { createFileRoute, Link } from "@tanstack/react-router";
import {
  ArrowDownRight,
  ArrowLeft,
  ArrowUpRight,
  ChevronRight,
  Coins,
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

import { currency, number, percent } from "../../lib/format";
import { qk } from "../../lib/queries";

export const Route = createFileRoute("/products/$id")({
  component: ProductDetailPage,
});

function ProductDetailPage() {
  const { id } = Route.useParams();
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
  }, []);

  const { data: product, isLoading } = useQuery(qk.product(id));

  if (isLoading) {
    return (
      <div className="flex h-64 items-center justify-center font-mono text-sm text-dim">
        Loading product telemetry & association rules...
      </div>
    );
  }

  if (!product) {
    return (
      <div className="panel-card p-8 text-center font-mono">
        <h2 className="text-lg font-bold text-foreground">Product Not Found</h2>
        <p className="mt-2 text-xs text-muted-foreground">
          Identifier #{id} was not found in the product database.
        </p>
        <div className="mt-4">
          <Link
            to="/products"
            className="inline-flex items-center gap-1.5 rounded-md bg-brand px-3 py-1.5 text-xs font-bold text-ink"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>Return to Catalog</span>
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6 pb-12">
      {/* Header and SKU breadcrumb */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between border-b border-line pb-4">
        <div>
          <Link
            to="/products"
            className="inline-flex items-center gap-1.5 text-xs font-mono text-dim hover:text-brand transition-colors mb-2"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>BACK TO CATALOG</span>
          </Link>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="font-display text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
              {product.description}
            </h1>
            <span className="rounded bg-panel px-2.5 py-0.5 text-xs font-mono text-brand border border-brand/30">
              SKU: {product.stockCode}
            </span>
            <span className="rounded bg-card px-2.5 py-0.5 text-xs font-mono text-muted-foreground border border-line">
              {product.category}
            </span>
          </div>
          <p className="mt-1 text-xs text-muted-foreground font-mono">
            Item ID #{product.id} • Purchased by {number(product.customerCount)} distinct customers
          </p>
        </div>

        {/* Momentum & Popularity */}
        <div className="flex items-center gap-3">
          <div className="rounded-xl border border-line bg-panel p-3">
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="text-dim">MOMENTUM</span>
              <span
                className={`font-bold inline-flex items-center ${
                  product.trendPct >= 0 ? "text-brand" : "text-risk"
                }`}
              >
                {product.trendPct >= 0 ? (
                  <ArrowUpRight className="h-3 w-3" />
                ) : (
                  <ArrowDownRight className="h-3 w-3" />
                )}
                {product.trendPct >= 0 ? "+" : ""}
                {product.trendPct}%
              </span>
            </div>
            <div className="mt-1 text-[11px] font-mono text-dim">
              Score: {percent(product.popularity, 0)}
            </div>
          </div>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="panel-card p-4">
          <span className="label-mono text-dim">GROSS REVENUE</span>
          <div className="mt-2 num text-2xl font-bold text-brand">
            {currency(product.revenue)}
          </div>
          <div className="mt-1 text-[11px] font-mono text-dim">
            Total sales generated
          </div>
        </div>

        <div className="panel-card p-4">
          <span className="label-mono text-dim">UNITS ORDERED</span>
          <div className="mt-2 num text-2xl font-bold text-foreground">
            {number(product.quantitySold)}
          </div>
          <div className="mt-1 text-[11px] font-mono text-dim">
            Across {product.customerCount} buyers
          </div>
        </div>

        <div className="panel-card p-4">
          <span className="label-mono text-dim">UNIT PRICE</span>
          <div className="mt-2 num text-2xl font-bold text-foreground">
            {currency(product.unitPrice, 2)}
          </div>
          <div className="mt-1 text-[11px] font-mono text-dim">
            Standard catalog listing price
          </div>
        </div>

        <div className="panel-card p-4 border-cyan/30 bg-panel/70">
          <div className="flex items-center justify-between">
            <span className="label-mono text-cyan">RECOMMENDER AFFINITY</span>
            <Sparkles className="h-4 w-4 text-cyan" />
          </div>
          <div className="mt-2 num text-2xl font-bold text-cyan">
            {percent(product.recommendationScore, 0)}
          </div>
          <div className="mt-1 text-[11px] font-mono text-dim">
            Cross-sell confidence score
          </div>
        </div>
      </div>

      {/* Monthly Sales History Chart */}
      <div className="panel-card p-4 sm:p-6">
        <div className="flex items-center justify-between border-b border-line/60 pb-3">
          <div>
            <span className="label-mono text-brand">SALES VELOCITY</span>
            <h3 className="font-display font-semibold text-base text-foreground">
              12-Month Sales History & Unit Volume
            </h3>
          </div>
          <div className="flex items-center gap-3 text-xs font-mono text-dim">
            <span className="flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-brand" /> Revenue (£)
            </span>
            <span className="flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-cyan" /> Units Sold
            </span>
          </div>
        </div>

        <div className="mt-6 h-64 w-full">
          {mounted && product.salesHistory ? (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={product.salesHistory}>
                <defs>
                  <linearGradient id="prodRevenueGrad" x1="0" y1="0" x2="0" y2="1">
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
                  yAxisId="rev"
                  tickFormatter={(val) => `£${val}`}
                  stroke="var(--dim)"
                  tick={{ fontSize: 10, fontFamily: "var(--font-mono)" }}
                />
                <YAxis
                  yAxisId="qty"
                  orientation="right"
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
                          <div className="mt-1 text-brand">Revenue: {currency(d.revenue)}</div>
                          <div className="text-cyan">Quantity: {number(d.quantity)} units</div>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Area
                  yAxisId="rev"
                  type="monotone"
                  dataKey="revenue"
                  stroke="var(--brand)"
                  strokeWidth={2}
                  fill="url(#prodRevenueGrad)"
                />
                <Bar yAxisId="qty" dataKey="quantity" fill="var(--cyan)" opacity={0.6} />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex h-full items-center justify-center font-mono text-xs text-dim">
              Loading sales trend...
            </div>
          )}
        </div>
      </div>

      {/* Two Columns: Market Basket (Frequently Bought Together) & Related Category Products */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Frequently Bought Together (pair support + lift, D25; not Apriori) */}
        <div className="panel-card p-4 sm:p-6">
          <div className="flex items-center justify-between border-b border-line/60 pb-3">
            <div>
              <span className="label-mono text-amber">MARKET BASKET ANALYSIS</span>
              <h3 className="font-display font-semibold text-base text-foreground">
                Frequently Bought Together
              </h3>
            </div>
            <ShoppingBag className="h-4 w-4 text-amber" />
          </div>

          <div className="mt-4 space-y-3">
            {product.boughtTogether.map((item) => (
              <div
                key={item.id}
                className="flex items-center justify-between rounded-lg border border-line bg-panel/60 p-3 hover:border-amber/40 transition-colors"
              >
                <div className="min-w-0 pr-3">
                  <h4 className="text-xs font-semibold text-foreground truncate">
                    {item.description}
                  </h4>
                  <div className="mt-1 flex items-center gap-2 text-[11px] font-mono text-dim">
                    <span>Association rule support:</span>
                    <span className="text-amber font-bold">{percent(item.support)}</span>
                  </div>
                </div>

                <Link
                  to="/products/$id"
                  params={{ id: item.id }}
                  className="shrink-0 inline-flex items-center gap-1 rounded bg-card px-2.5 py-1 text-xs font-mono text-foreground hover:bg-card2 hover:text-amber border border-line"
                >
                  <span>View</span>
                  <ChevronRight className="h-3 w-3" />
                </Link>
              </div>
            ))}
          </div>
        </div>

        {/* Category Affinity & Cross-Sells */}
        <div className="panel-card p-4 sm:p-6">
          <div className="flex items-center justify-between border-b border-line/60 pb-3">
            <div>
              <span className="label-mono text-cyan">CATEGORY AFFINITY</span>
              <h3 className="font-display font-semibold text-base text-foreground">
                Related Items in {product.category}
              </h3>
            </div>
            <Layers className="h-4 w-4 text-cyan" />
          </div>

          <div className="mt-4 space-y-3">
            {product.relatedProducts.map((rel) => (
              <div
                key={rel.id}
                className="flex items-center justify-between rounded-lg border border-line bg-panel/60 p-3 hover:border-cyan/40 transition-colors"
              >
                <div className="min-w-0 pr-3">
                  <h4 className="text-xs font-semibold text-foreground truncate">
                    {rel.description}
                  </h4>
                  <div className="mt-1 flex items-center gap-2 text-[11px] font-mono text-dim">
                    <span>Cross-sell affinity score:</span>
                    <span className="text-cyan font-bold">{percent(rel.affinity, 0)}</span>
                  </div>
                </div>

                <Link
                  to="/products/$id"
                  params={{ id: rel.id }}
                  className="shrink-0 inline-flex items-center gap-1 rounded bg-card px-2.5 py-1 text-xs font-mono text-foreground hover:bg-card2 hover:text-cyan border border-line"
                >
                  <span>View</span>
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
