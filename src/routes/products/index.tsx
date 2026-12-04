import { useQuery } from "@tanstack/react-query";
import { createFileRoute, Link } from "@tanstack/react-router";
import {
  ArrowDownRight,
  ArrowUpDown,
  ArrowUpRight,
  ChevronRight,
  Filter,
  Package,
  Search,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import { currency, number, percent } from "../../lib/format";
import { qk } from "../../lib/queries";
import type { Product } from "../../lib/types";

export const Route = createFileRoute("/products/")({
  component: ProductsListPage,
});

type SortField = "revenue" | "quantitySold" | "unitPrice" | "popularity" | "trendPct";
type SortOrder = "asc" | "desc";

const PAGE_SIZE = 25;

/** Page buttons to show: first, last, and the current page +-1, with gaps as "…".
 * e.g. (7, 152) -> [1, "…", 6, 7, 8, "…", 152]. Keeps the bar short for a 150-page catalog. */
function pageList(current: number, total: number): (number | "…")[] {
  const keep = new Set([1, total, current - 1, current, current + 1].filter((n) => n >= 1 && n <= total));
  const sorted = [...keep].sort((a, b) => a - b);
  const out: (number | "…")[] = [];
  sorted.forEach((n, i) => {
    if (i > 0 && n - sorted[i - 1]! > 1) out.push("…");
    out.push(n);
  });
  return out;
}

function ProductsListPage() {
  const [search, setSearch] = useState("");
  const [selectedCategory, setSelectedCategory] = useState<string>("All");
  const [sortField, setSortField] = useState<SortField>("revenue");
  const [sortOrder, setSortOrder] = useState<SortOrder>("desc");

  const { data: products = [], isLoading } = useQuery(qk.products());

  const categories = useMemo(() => {
    const set = new Set<string>();
    products.forEach((p) => set.add(p.category));
    return ["All", ...Array.from(set)];
  }, [products]);

  const filteredProducts = useMemo(() => {
    return products.filter((p) => {
      const matchSearch =
        !search ||
        `${p.stockCode} ${p.description} ${p.category}`
          .toLowerCase()
          .includes(search.toLowerCase());
      const matchCategory = selectedCategory === "All" || p.category === selectedCategory;
      return matchSearch && matchCategory;
    });
  }, [products, search, selectedCategory]);

  const sortedProducts = useMemo(() => {
    return [...filteredProducts].sort((a, b) => {
      const aVal = a[sortField];
      const bVal = b[sortField];
      if (aVal < bVal) return sortOrder === "asc" ? -1 : 1;
      if (aVal > bVal) return sortOrder === "asc" ? 1 : -1;
      return 0;
    });
  }, [filteredProducts, sortField, sortOrder]);

  // Client-side pagination: the API sends the whole catalog once (cached by React Query);
  // filter -> sort -> slice happens in the browser, so paging is instant and needs no requests.
  const [page, setPage] = useState(1);
  // A new search / category / sort changes the result set: start again from page 1.
  useEffect(() => setPage(1), [search, selectedCategory, sortField, sortOrder]);
  const pageCount = Math.max(1, Math.ceil(sortedProducts.length / PAGE_SIZE));
  const currentPage = Math.min(page, pageCount); // clamp in case the list shrank
  const firstRow = (currentPage - 1) * PAGE_SIZE;
  const pageRows = sortedProducts.slice(firstRow, firstRow + PAGE_SIZE);

  const handleSort = (field: SortField) => {
    if (sortField === field) {
      setSortOrder(sortOrder === "asc" ? "desc" : "asc");
    } else {
      setSortField(field);
      setSortOrder("desc");
    }
  };

  const totalCatalogRevenue = products.reduce((a, c) => a + c.revenue, 0);
  const totalUnitsSold = products.reduce((a, c) => a + c.quantitySold, 0);

  return (
    <div className="space-y-6 pb-12">
      {/* Header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between border-b border-line pb-4">
        <div>
          <div className="flex items-center gap-2">
            <Package className="h-4 w-4 text-cyan" />
            <span className="label-mono text-dim">
              CATALOG INTELLIGENCE // BOUGHT-TOGETHER (LIFT)
            </span>
          </div>
          <h1 className="mt-1 font-display text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
            Product Catalog
          </h1>
          <p className="mt-1 text-xs text-muted-foreground font-mono">
            SKU velocity, basket affinity metrics, and automated cross-sell recommendations
          </p>
        </div>

        {/* Telemetry Stat Pills */}
        <div className="flex flex-wrap gap-2 text-xs font-mono">
          <div className="rounded-lg border border-line bg-panel px-3 py-1.5">
            <span className="text-dim">TOTAL SKUs: </span>
            <span className="text-foreground font-bold">{products.length}</span>
          </div>
          <div className="rounded-lg border border-line bg-panel px-3 py-1.5">
            <span className="text-dim">UNITS MOVED: </span>
            <span className="text-cyan font-bold">{number(totalUnitsSold)}</span>
          </div>
          <div className="rounded-lg border border-line bg-panel px-3 py-1.5">
            <span className="text-dim">GROSS REVENUE: </span>
            <span className="text-brand font-bold">{currency(totalCatalogRevenue)}</span>
          </div>
        </div>
      </div>

      {/* Filter and Search Bar */}
      <div className="panel-card p-4 space-y-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {/* Search Input */}
          <div className="relative">
            <Search className="absolute left-3 top-2.5 h-4 w-4 text-dim" />
            <input
              type="text"
              placeholder="Search by code, product description or category..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="w-full rounded-md border border-line bg-ink pl-9 pr-3 py-2 text-xs font-mono text-foreground placeholder:text-dim focus:border-brand focus:outline-none"
            />
          </div>

          {/* Category Filter */}
          <div className="flex items-center gap-2">
            <span className="label-mono text-[10px] text-dim whitespace-nowrap">CATEGORY:</span>
            <select
              value={selectedCategory}
              onChange={(e) => setSelectedCategory(e.target.value)}
              className="w-full rounded-md border border-line bg-ink px-2.5 py-2 text-xs font-mono text-foreground focus:border-brand focus:outline-none"
            >
              {categories.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>

          {/* Result Count and Reset */}
          <div className="flex items-center justify-end text-xs font-mono text-dim">
            <span>Showing {sortedProducts.length} of {products.length} SKUs</span>
          </div>
        </div>
      </div>

      {/* Product Table */}
      <div className="panel-card overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead>
              <tr className="border-b border-line bg-panel/70 text-dim">
                <th className="py-3 px-4 font-semibold">SKU CODE</th>
                <th className="py-3 px-4 font-semibold">ITEM DESCRIPTION</th>
                <th className="py-3 px-4 font-semibold">CATEGORY</th>
                <th
                  onClick={() => handleSort("unitPrice")}
                  className="py-3 px-4 font-semibold text-right cursor-pointer hover:text-foreground"
                >
                  <div className="inline-flex items-center gap-1">
                    <span>UNIT PRICE</span>
                    <ArrowUpDown className="h-3 w-3" />
                  </div>
                </th>
                <th
                  onClick={() => handleSort("quantitySold")}
                  className="py-3 px-4 font-semibold text-right cursor-pointer hover:text-foreground"
                >
                  <div className="inline-flex items-center gap-1">
                    <span>QTY SOLD</span>
                    <ArrowUpDown className="h-3 w-3" />
                  </div>
                </th>
                <th
                  onClick={() => handleSort("revenue")}
                  className="py-3 px-4 font-semibold text-right cursor-pointer hover:text-foreground"
                >
                  <div className="inline-flex items-center gap-1">
                    <span>GROSS REVENUE</span>
                    <ArrowUpDown className="h-3 w-3" />
                  </div>
                </th>
                <th
                  onClick={() => handleSort("popularity")}
                  className="py-3 px-4 font-semibold text-center cursor-pointer hover:text-foreground"
                >
                  <div className="inline-flex items-center gap-1">
                    <span>POPULARITY</span>
                    <ArrowUpDown className="h-3 w-3" />
                  </div>
                </th>
                <th
                  onClick={() => handleSort("trendPct")}
                  className="py-3 px-4 font-semibold text-right cursor-pointer hover:text-foreground"
                >
                  <div className="inline-flex items-center gap-1">
                    <span>MOM TREND</span>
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
                    Querying product inventory...
                  </td>
                </tr>
              ) : sortedProducts.length === 0 ? (
                <tr>
                  <td colSpan={9} className="py-8 text-center text-dim font-mono">
                    No products matched your search parameters.
                  </td>
                </tr>
              ) : (
                pageRows.map((p) => (
                  <tr key={p.id} className="hover:bg-panel/50 transition-colors">
                    <td className="py-3 px-4 font-bold text-foreground">{p.stockCode}</td>
                    <td className="py-3 px-4 font-medium text-foreground max-w-sm truncate">
                      <Link
                        to="/products/$id"
                        params={{ id: p.id }}
                        className="hover:text-brand transition-colors"
                      >
                        {p.description}
                      </Link>
                    </td>
                    <td className="py-3 px-4">
                      <span className="rounded bg-card px-2 py-0.5 text-[10px] text-muted-foreground border border-line">
                        {p.category}
                      </span>
                    </td>
                    <td className="py-3 px-4 text-right num text-foreground">
                      {currency(p.unitPrice, 2)}
                    </td>
                    <td className="py-3 px-4 text-right num text-foreground font-semibold">
                      {number(p.quantitySold)}
                    </td>
                    <td className="py-3 px-4 text-right num font-semibold text-brand">
                      {currency(p.revenue)}
                    </td>
                    <td className="py-3 px-4">
                      <div className="flex flex-col items-center">
                        <span className="num text-[11px] text-cyan font-bold">
                          {percent(p.popularity, 0)}
                        </span>
                        <div className="mt-1 h-1.5 w-16 rounded-full bg-panel">
                          <div
                            className="h-1.5 rounded-full bg-cyan"
                            style={{ width: `${p.popularity * 100}%` }}
                          />
                        </div>
                      </div>
                    </td>
                    <td className="py-3 px-4 text-right">
                      <span
                        className={`inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[11px] font-semibold ${
                          p.trendPct >= 0
                            ? "bg-brand/15 text-brand"
                            : "bg-risk/15 text-risk"
                        }`}
                      >
                        {p.trendPct >= 0 ? (
                          <ArrowUpRight className="h-3 w-3" />
                        ) : (
                          <ArrowDownRight className="h-3 w-3" />
                        )}
                        {p.trendPct >= 0 ? "+" : ""}
                        {p.trendPct}%
                      </span>
                    </td>
                    <td className="py-3 px-4 text-right">
                      <Link
                        to="/products/$id"
                        params={{ id: p.id }}
                        className="inline-flex items-center gap-1 rounded bg-card px-2 py-1 text-[11px] text-foreground hover:bg-card2 hover:text-brand border border-line transition-colors"
                      >
                        <span>Affinity</span>
                        <ChevronRight className="h-3 w-3" />
                      </Link>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination bar */}
        {sortedProducts.length > 0 && (
          <div className="flex flex-col items-center justify-between gap-3 border-t border-line px-4 py-3 text-xs font-mono sm:flex-row">
            <span className="text-dim">
              Showing {number(firstRow + 1)}–{number(firstRow + pageRows.length)} of{" "}
              {number(sortedProducts.length)} products
            </span>
            <div className="flex items-center gap-1">
              <button
                onClick={() => setPage(currentPage - 1)}
                disabled={currentPage === 1}
                className="rounded border border-line px-2 py-1 text-muted-foreground enabled:hover:text-foreground disabled:opacity-40"
              >
                ‹ Prev
              </button>
              {pageList(currentPage, pageCount).map((n, i) =>
                n === "…" ? (
                  <span key={`gap-${i}`} className="px-1 text-dim">
                    …
                  </span>
                ) : (
                  <button
                    key={n}
                    onClick={() => setPage(n)}
                    aria-current={n === currentPage ? "page" : undefined}
                    className={`min-w-8 rounded border px-2 py-1 ${
                      n === currentPage
                        ? "border-brand/40 bg-brand/15 text-brand font-semibold"
                        : "border-line text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    {n}
                  </button>
                ),
              )}
              <button
                onClick={() => setPage(currentPage + 1)}
                disabled={currentPage === pageCount}
                className="rounded border border-line px-2 py-1 text-muted-foreground enabled:hover:text-foreground disabled:opacity-40"
              >
                Next ›
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
