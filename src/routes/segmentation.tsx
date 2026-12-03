import { useQuery } from "@tanstack/react-query";
import { createFileRoute, Link } from "@tanstack/react-router";
import {
  ChevronRight,
  Info,
  Layers,
  Sparkles,
  Target,
  TrendingUp,
  Users,
} from "lucide-react";
import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";

import { compactCurrency, currency, number, percent } from "../lib/format";
import { qk } from "../lib/queries";
import type { SegmentName } from "../lib/types";

export const Route = createFileRoute("/segmentation")({
  component: SegmentationPage,
});

const SEGMENT_COLORS: Record<SegmentName, string> = {
  Champions: "var(--brand)",
  "Loyal Customers": "var(--cyan)",
  "Potential Loyalists": "var(--violet)",
  "New Customers": "var(--amber)",
  "At Risk": "var(--risk)",
  "Lost Customers": "oklch(0.55 0.02 250)",
};

const STRATEGIC_PLAYBOOK: Record<
  SegmentName,
  { objective: string; recommendation: string; channel: string }
> = {
  Champions: {
    objective: "Reward & Retain",
    recommendation: "Offer exclusive VIP early access, loyalty tier perks, and personalized concierge support.",
    channel: "Direct Email / Private Preview",
  },
  "Loyal Customers": {
    objective: "Upsell & Advocate",
    recommendation: "Present premium bundle cross-sells and referral programs with reward points.",
    channel: "In-App Banners / Push Notifications",
  },
  "Potential Loyalists": {
    objective: "Habit Formation",
    recommendation: "Trigger time-sensitive incentives for second and third repeat purchases within 30 days.",
    channel: "Automated Lifecycle Flows",
  },
  "New Customers": {
    objective: "Onboarding & Education",
    recommendation: "Provide welcome onboarding guides, best-seller discovery kits, and customer support check-ins.",
    channel: "Welcome Drip Series",
  },
  "At Risk": {
    objective: "Reactivate & Intervene",
    recommendation: "Send personalized 'We Miss You' discount vouchers and feature newly replenished stock.",
    channel: "Winback Email / SMS",
  },
  "Lost Customers": {
    objective: "Re-engage or Archive",
    recommendation: "Run seasonal clearance promotions; suppress from high-cost ad campaigns to protect CAC.",
    channel: "Periodic Seasonal Broadcast",
  },
};

function SegmentationPage() {
  const [mounted, setMounted] = useState(false);
  const [activeSegment, setActiveSegment] = useState<SegmentName | "All">("All");

  useEffect(() => {
    setMounted(true);
  }, []);

  const { data: segments = [] } = useQuery(qk.segments());
  const { data: clusters = [] } = useQuery(qk.clusters());

  const filteredClusters =
    activeSegment === "All"
      ? clusters
      : clusters.filter((c) => c.segment === activeSegment);

  return (
    <div className="space-y-6 pb-12">
      {/* Header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between border-b border-line pb-4">
        <div>
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-violet" />
            <span className="label-mono text-dim">BEHAVIORAL MODEL // K-MEANS & RFM ENGINE</span>
          </div>
          <h1 className="mt-1 font-display text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
            Customer Segmentation
          </h1>
          <p className="mt-1 text-xs text-muted-foreground font-mono">
            K-Means (k = 4) on recency, purchase days, spend, order value, product range and tenure
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Link
            to="/customers"
            className="flex items-center gap-1.5 rounded-lg border border-line bg-panel px-3 py-1.5 text-xs font-mono text-foreground hover:bg-card transition-colors"
          >
            <span>View All Customers</span>
            <ChevronRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      </div>

      {/* Segment Cards Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {segments.map((seg) => {
          const isSelected = activeSegment === seg.name;
          const playbook = STRATEGIC_PLAYBOOK[seg.name];

          return (
            <div
              key={seg.id}
              onClick={() => setActiveSegment(isSelected ? "All" : seg.name)}
              className={`panel-card p-4 cursor-pointer transition-all hover:border-brand/40 ${
                isSelected ? "border-brand shadow-lg ring-1 ring-brand/40 bg-panel/80" : ""
              }`}
            >
              <div className="flex items-start justify-between">
                <div className="flex items-center gap-2">
                  <span
                    className="h-3 w-3 rounded-full shrink-0"
                    style={{ backgroundColor: SEGMENT_COLORS[seg.name] }}
                  />
                  <h3 className="font-display font-bold text-sm text-foreground">
                    {seg.name}
                  </h3>
                </div>
                <span className="rounded bg-card px-2 py-0.5 text-[10px] font-mono text-dim border border-line">
                  {percent(seg.share)} share
                </span>
              </div>

              <p className="mt-2 text-xs text-muted-foreground line-clamp-2">
                {seg.description}
              </p>

              <div className="mt-4 grid grid-cols-3 gap-2 border-t border-line/60 pt-3 text-center font-mono">
                <div>
                  <div className="text-[10px] text-dim">CLIENTS</div>
                  <div className="mt-0.5 num text-xs font-bold text-foreground">
                    {number(seg.customerCount)}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-dim">AVG SPEND</div>
                  <div className="mt-0.5 num text-xs font-bold text-brand">
                    {currency(seg.avgRevenue)}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-dim">RECENCY</div>
                  <div className="mt-0.5 num text-xs font-bold text-foreground">
                    {seg.avgRecencyDays.toFixed(2)}d
                  </div>
                </div>
              </div>

              <div className="mt-3 rounded bg-card/60 p-2 text-[11px] font-mono text-dim border border-line/40">
                <span className="text-foreground font-semibold">Playbook: </span>
                {playbook?.objective}
              </div>
            </div>
          );
        })}
      </div>

      {/* Cluster Scatter Plot View */}
      <div className="panel-card p-4 sm:p-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between border-b border-line/60 pb-4">
          <div>
            <div className="flex items-center gap-2">
              <span className="label-mono text-brand">CLUSTER TOPOLOGY</span>
              <span className="text-dim font-mono text-xs">
                // {activeSegment === "All" ? "ALL CLUSTERS" : activeSegment.toUpperCase()}
              </span>
            </div>
            <h2 className="font-display text-lg font-semibold text-foreground">
              Behavioral Space: Frequency vs Monetary Value
            </h2>
          </div>

          <div className="flex items-center gap-2">
            {activeSegment !== "All" && (
              <button
                onClick={() => setActiveSegment("All")}
                className="text-xs font-mono text-brand hover:underline"
              >
                Reset filter (showing all)
              </button>
            )}
          </div>
        </div>

        <div className="mt-6 h-80 w-full">
          {mounted && filteredClusters.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" opacity={0.3} />
                <XAxis
                  type="number"
                  dataKey="frequency"
                  name="Orders"
                  unit=" orders"
                  stroke="var(--dim)"
                  tick={{ fontSize: 11, fontFamily: "var(--font-mono)" }}
                />
                <YAxis
                  type="number"
                  dataKey="monetary"
                  name="Spend"
                  tickFormatter={(val: number) => compactCurrency(val)}
                  stroke="var(--dim)"
                  tick={{ fontSize: 11, fontFamily: "var(--font-mono)" }}
                />
                <ZAxis range={[50, 180]} />
                <Tooltip
                  cursor={{ strokeDasharray: "3 3" }}
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const data = payload[0].payload;
                      return (
                        <div className="rounded-lg border border-line bg-card p-3 font-mono text-xs shadow-xl">
                          <div className="font-bold text-foreground">Client #{data.id}</div>
                          <div className="text-brand font-semibold mt-1">
                            Segment: {data.segment}
                          </div>
                          <div className="text-muted-foreground mt-1">
                            Orders: {data.frequency} | Spend: {currency(data.monetary)}
                          </div>
                          <div className="text-dim">Recency: {data.recencyDays} days ago</div>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Scatter data={filteredClusters}>
                  {filteredClusters.map((entry, index) => (
                    <Cell
                      key={`cell-${index}`}
                      fill={SEGMENT_COLORS[entry.segment as SegmentName] || "var(--brand)"}
                      opacity={0.8}
                    />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex h-full items-center justify-center font-mono text-xs text-dim">
              Loading cluster visualization...
            </div>
          )}
        </div>
      </div>

      {/* Strategic Cohort Playbook & Benchmark Table */}
      <div className="panel-card p-4 sm:p-6">
        <div className="border-b border-line/60 pb-3">
          <span className="label-mono text-cyan">MARKETING OPERATIONS</span>
          <h3 className="font-display font-semibold text-lg text-foreground">
            Segment Playbook & Retention Strategy
          </h3>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead>
              <tr className="border-b border-line text-dim">
                <th className="pb-3 font-semibold">SEGMENT</th>
                <th className="pb-3 font-semibold">STRATEGIC GOAL</th>
                <th className="pb-3 font-semibold">ACTIONABLE RECOMMENDATION</th>
                <th className="pb-3 font-semibold">RECOMMENDED CHANNEL</th>
                <th className="pb-3 text-right font-semibold">ACTION</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line/40">
              {segments.map((seg) => {
                const playbook = STRATEGIC_PLAYBOOK[seg.name];
                return (
                  <tr key={seg.id} className="hover:bg-panel/50">
                    <td className="py-3 font-bold text-foreground">
                      <div className="flex items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 rounded-full"
                          style={{ backgroundColor: SEGMENT_COLORS[seg.name] }}
                        />
                        <span>{seg.name}</span>
                      </div>
                    </td>
                    <td className="py-3 font-semibold text-brand">{playbook?.objective}</td>
                    <td className="py-3 text-muted-foreground max-w-md">
                      {playbook?.recommendation}
                    </td>
                    <td className="py-3">
                      <span className="rounded bg-card px-2 py-0.5 text-[10px] text-dim border border-line">
                        {playbook?.channel}
                      </span>
                    </td>
                    <td className="py-3 text-right">
                      <Link
                        to="/customers"
                        className="inline-flex items-center gap-1 rounded bg-card px-2 py-1 text-[11px] text-foreground hover:bg-card2 hover:text-brand border border-line"
                      >
                        <span>Filter</span>
                        <ChevronRight className="h-3 w-3" />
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
