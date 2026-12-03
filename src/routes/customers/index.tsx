import { useQuery } from "@tanstack/react-query";
import { createFileRoute, Link } from "@tanstack/react-router";
import {
  AlertTriangle,
  ArrowUpDown,
  ChevronLeft,
  ChevronRight,
  Filter,
  Search,
  SlidersHorizontal,
  Users,
} from "lucide-react";
import { useMemo, useState } from "react";

import { currency, number, percent } from "../../lib/format";
import { qk } from "../../lib/queries";
import type { RiskLevel, SegmentName } from "../../lib/types";

export const Route = createFileRoute("/customers/")({
  component: CustomersListPage,
});

const SEGMENTS: (SegmentName | "All")[] = [
  "All",
  "Champions",
  "Loyal Customers",
  "Potential Loyalists",
  "New Customers",
  "At Risk",
  "Lost Customers",
];

const RISK_LEVELS: (RiskLevel | "All")[] = ["All", "Low", "Medium", "High"];

type SortField = "monetary" | "recencyDays" | "frequency" | "churnProbability" | "predictedValue90d";
type SortOrder = "asc" | "desc";

function CustomersListPage() {
  const [search, setSearch] = useState("");
  const [selectedSegment, setSelectedSegment] = useState<SegmentName | "All">("All");
  const [selectedRisk, setSelectedRisk] = useState<RiskLevel | "All">("All");
  const [selectedCountry, setSelectedCountry] = useState<string>("All");
  const [sortField, setSortField] = useState<SortField>("monetary");
  const [sortOrder, setSortOrder] = useState<SortOrder>("desc");
  const [page, setPage] = useState(1);
  const pageSize = 15;

  const { data: countries } = useQuery(qk.countryList());

  const filterParams = useMemo(
    () => ({
      search: search || undefined,
      segment: selectedSegment !== "All" ? selectedSegment : undefined,
      risk: selectedRisk !== "All" ? selectedRisk : undefined,
      country: selectedCountry !== "All" ? selectedCountry : undefined,
    }),
    [search, selectedSegment, selectedRisk, selectedCountry],
  );

  const { data: customers = [], isLoading } = useQuery(qk.customers(filterParams));

  // Client-side sorting
  const sortedCustomers = useMemo(() => {
    return [...customers].sort((a, b) => {
      const aVal = a[sortField];
      const bVal = b[sortField];
      if (aVal < bVal) return sortOrder === "asc" ? -1 : 1;
      if (aVal > bVal) return sortOrder === "asc" ? 1 : -1;
      return 0;
    });
  }, [customers, sortField, sortOrder]);

  const totalPages = Math.max(1, Math.ceil(sortedCustomers.length / pageSize));
  const paginatedCustomers = sortedCustomers.slice((page - 1) * pageSize, page * pageSize);

  const handleSort = (field: SortField) => {
    if (sortField === field) {
      setSortOrder(sortOrder === "asc" ? "desc" : "asc");
    } else {
      setSortField(field);
      setSortOrder("desc");
    }
    setPage(1);
  };

  const highRiskCount = customers.filter((c) => c.riskLevel === "High").length;
  const avgPredicted90d = customers.length
    ? customers.reduce((a, c) => a + c.predictedValue90d, 0) / customers.length
    : 0;

  return (
    <div className="space-y-6 pb-12">
      {/* Header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between border-b border-line pb-4">
        <div>
          <div className="flex items-center gap-2">
            <Users className="h-4 w-4 text-brand" />
            <span className="label-mono text-dim">COHORT EXPLORER // RFM & CLV INTELLIGENCE</span>
          </div>
          <h1 className="mt-1 font-display text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
            Customer Directory
          </h1>
          <p className="mt-1 text-xs text-muted-foreground font-mono">
            Granular behavioral segmentation, inactivity risks, and 90-day predictive value
          </p>
        </div>

        {/* Telemetry Stat Pills */}
        <div className="flex flex-wrap gap-2 text-xs font-mono">
          <div className="rounded-lg border border-line bg-panel px-3 py-1.5">
            <span
              className="text-dim"
              title="One page of up to 200 customers, highest predicted 90-day value first"
            >
              SHOWN:{" "}
            </span>
            <span className="text-foreground font-bold">{customers.length}</span>
          </div>
          <div className="rounded-lg border border-line bg-panel px-3 py-1.5">
            <span className="text-dim">HIGH RISK: </span>
            <span className="text-risk font-bold">{highRiskCount}</span>
          </div>
          <div className="rounded-lg border border-line bg-panel px-3 py-1.5">
            <span className="text-dim">AVG 90-D VALUE: </span>
            <span className="text-brand font-bold">{currency(avgPredicted90d)}</span>
          </div>
        </div>
      </div>

      {/* Filter and Search Bar */}
      <div className="panel-card p-4 space-y-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {/* Search Input */}
          <div className="relative">
            <Search className="absolute left-3 top-2.5 h-4 w-4 text-dim" />
            <input
              type="text"
              placeholder="Search by ID, country or segment..."
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setPage(1);
              }}
              className="w-full rounded-md border border-line bg-ink pl-9 pr-3 py-2 text-xs font-mono text-foreground placeholder:text-dim focus:border-brand focus:outline-none"
            />
          </div>

          {/* Segment Filter */}
          <div className="flex items-center gap-2">
            <span className="label-mono text-[10px] text-dim whitespace-nowrap">SEGMENT:</span>
            <select
              value={selectedSegment}
              onChange={(e) => {
                setSelectedSegment(e.target.value as SegmentName | "All");
                setPage(1);
              }}
              className="w-full rounded-md border border-line bg-ink px-2.5 py-2 text-xs font-mono text-foreground focus:border-brand focus:outline-none"
            >
              {SEGMENTS.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>

          {/* Risk Level Filter */}
          <div className="flex items-center gap-2">
            <span className="label-mono text-[10px] text-dim whitespace-nowrap">RISK:</span>
            <select
              value={selectedRisk}
              onChange={(e) => {
                setSelectedRisk(e.target.value as RiskLevel | "All");
                setPage(1);
              }}
              className="w-full rounded-md border border-line bg-ink px-2.5 py-2 text-xs font-mono text-foreground focus:border-brand focus:outline-none"
            >
              {RISK_LEVELS.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
          </div>

          {/* Country Filter */}
          <div className="flex items-center gap-2">
            <span className="label-mono text-[10px] text-dim whitespace-nowrap">GEO:</span>
            <select
              value={selectedCountry}
              onChange={(e) => {
                setSelectedCountry(e.target.value);
                setPage(1);
              }}
              className="w-full rounded-md border border-line bg-ink px-2.5 py-2 text-xs font-mono text-foreground focus:border-brand focus:outline-none"
            >
              <option value="All">All Countries</option>
              {countries?.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Active Filters Clear Button */}
        {(search || selectedSegment !== "All" || selectedRisk !== "All" || selectedCountry !== "All") && (
          <div className="flex items-center justify-between pt-2 border-t border-line/40 text-xs font-mono">
            <span className="text-dim">
              Filtering active — {customers.length} records found
            </span>
            <button
              onClick={() => {
                setSearch("");
                setSelectedSegment("All");
                setSelectedRisk("All");
                setSelectedCountry("All");
                setPage(1);
              }}
              className="text-brand hover:underline"
            >
              Reset filters
            </button>
          </div>
        )}
      </div>

      {/* Customers Table */}
      <div className="panel-card overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead>
              <tr className="border-b border-line bg-panel/70 text-dim">
                <th className="py-3 px-4 font-semibold">CUSTOMER</th>
                <th className="py-3 px-4 font-semibold">SEGMENT</th>
                <th
                  onClick={() => handleSort("recencyDays")}
                  className="py-3 px-4 font-semibold text-right cursor-pointer hover:text-foreground"
                >
                  <div className="inline-flex items-center gap-1">
                    <span>RECENCY</span>
                    <ArrowUpDown className="h-3 w-3" />
                  </div>
                </th>
                <th
                  onClick={() => handleSort("frequency")}
                  className="py-3 px-4 font-semibold text-right cursor-pointer hover:text-foreground"
                >
                  <div className="inline-flex items-center gap-1">
                    <span>ORDERS</span>
                    <ArrowUpDown className="h-3 w-3" />
                  </div>
                </th>
                <th
                  onClick={() => handleSort("monetary")}
                  className="py-3 px-4 font-semibold text-right cursor-pointer hover:text-foreground"
                >
                  <div className="inline-flex items-center gap-1">
                    <span>LIFETIME SPEND</span>
                    <ArrowUpDown className="h-3 w-3" />
                  </div>
                </th>
                <th className="py-3 px-4 font-semibold text-right">AOV</th>
                <th
                  onClick={() => handleSort("churnProbability")}
                  className="py-3 px-4 font-semibold text-center cursor-pointer hover:text-foreground"
                >
                  <div className="inline-flex items-center gap-1">
                    <span>CHURN PROB</span>
                    <ArrowUpDown className="h-3 w-3" />
                  </div>
                </th>
                <th
                  onClick={() => handleSort("predictedValue90d")}
                  className="py-3 px-4 font-semibold text-right cursor-pointer hover:text-foreground"
                >
                  <div className="inline-flex items-center gap-1">
                    <span>90D VALUE</span>
                    <ArrowUpDown className="h-3 w-3" />
                  </div>
                </th>
                <th className="py-3 px-4 font-semibold text-right">ACTION</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line/40">
              {isLoading ? (
                <tr>
                  <td colSpan={9} className="py-8 text-center text-dim font-mono">
                    Querying customer database...
                  </td>
                </tr>
              ) : paginatedCustomers.length === 0 ? (
                <tr>
                  <td colSpan={9} className="py-8 text-center text-dim font-mono">
                    No customers match the current filter criteria.
                  </td>
                </tr>
              ) : (
                paginatedCustomers.map((c) => (
                  <tr key={c.id} className="hover:bg-panel/50 transition-colors">
                    <td className="py-3 px-4 font-medium text-foreground">
                      <Link
                        to="/customers/$id"
                        params={{ id: c.id }}
                        className="hover:text-brand transition-colors font-bold"
                      >
                        #{c.id}
                      </Link>
                      <div className="text-[10px] text-dim">{c.country}</div>
                    </td>
                    <td className="py-3 px-4">
                      <span
                        className={`inline-flex items-center rounded px-2 py-0.5 text-[10px] font-semibold border ${
                          c.segment === "Champions"
                            ? "bg-brand/10 text-brand border-brand/30"
                            : c.segment === "Loyal Customers"
                            ? "bg-cyan/10 text-cyan border-cyan/30"
                            : c.segment === "Potential Loyalists"
                            ? "bg-violet/10 text-violet border-violet/30"
                            : c.segment === "New Customers"
                            ? "bg-amber/10 text-amber border-amber/30"
                            : "bg-risk/10 text-risk border-risk/30"
                        }`}
                      >
                        {c.segment}
                      </span>
                    </td>
                    <td className="py-3 px-4 text-right num text-foreground">
                      {c.recencyDays}d ago
                    </td>
                    <td className="py-3 px-4 text-right num text-foreground font-semibold">
                      {c.frequency}
                    </td>
                    <td className="py-3 px-4 text-right num font-semibold text-foreground">
                      {currency(c.monetary)}
                    </td>
                    <td className="py-3 px-4 text-right num text-dim">
                      {currency(c.avgOrderValue, 0)}
                    </td>
                    <td className="py-3 px-4">
                      <div className="flex flex-col items-center">
                        <div className="flex items-center gap-1.5">
                          <span
                            className={`num text-[11px] font-bold ${
                              c.riskLevel === "High"
                                ? "text-risk"
                                : c.riskLevel === "Medium"
                                ? "text-amber"
                                : "text-brand"
                            }`}
                          >
                            {percent(c.churnProbability, 0)}
                          </span>
                          <span className="text-[10px] text-dim">({c.riskLevel})</span>
                        </div>
                        <div className="mt-1 h-1.5 w-16 rounded-full bg-panel">
                          <div
                            className={`h-1.5 rounded-full ${
                              c.riskLevel === "High"
                                ? "bg-risk"
                                : c.riskLevel === "Medium"
                                ? "bg-amber"
                                : "bg-brand"
                            }`}
                            style={{ width: `${c.churnProbability * 100}%` }}
                          />
                        </div>
                      </div>
                    </td>
                    <td className="py-3 px-4 text-right num font-semibold text-brand">
                      {currency(c.predictedValue90d)}
                    </td>
                    <td className="py-3 px-4 text-right">
                      <Link
                        to="/customers/$id"
                        params={{ id: c.id }}
                        className="inline-flex items-center gap-1 rounded bg-card px-2 py-1 text-[11px] text-foreground hover:bg-card2 hover:text-brand border border-line transition-colors"
                      >
                        <span>Profile</span>
                        <ChevronRight className="h-3 w-3" />
                      </Link>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination Footer */}
        {totalPages > 1 && (
          <div className="flex items-center justify-between border-t border-line bg-panel/40 px-4 py-3 text-xs font-mono">
            <span className="text-dim">
              Showing {(page - 1) * pageSize + 1}–
              {Math.min(page * pageSize, sortedCustomers.length)} of {sortedCustomers.length}{" "}
              clients
            </span>
            <div className="flex items-center gap-1">
              <button
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                disabled={page === 1}
                className="flex items-center gap-1 rounded border border-line bg-card px-2.5 py-1 text-foreground hover:bg-card2 disabled:opacity-40"
              >
                <ChevronLeft className="h-3 w-3" />
                <span>Prev</span>
              </button>
              <span className="px-2 text-dim">
                Page {page} of {totalPages}
              </span>
              <button
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                disabled={page === totalPages}
                className="flex items-center gap-1 rounded border border-line bg-card px-2.5 py-1 text-foreground hover:bg-card2 disabled:opacity-40"
              >
                <span>Next</span>
                <ChevronRight className="h-3 w-3" />
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
