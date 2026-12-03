/**
 * HTTP implementation of the service layer: the same functions as the mock `api` object in
 * ./api.ts, but each one calls the FastAPI backend (backend/app/main.py) under API_BASE_URL.
 *
 * Where it sits: React components -> queries.ts -> api.ts (picks mock or THIS) -> fetch -> FastAPI
 * Enable it with VITE_USE_REAL_API=true (see api.ts). The mock stays the default, so the
 * Lovable preview keeps working without a backend.
 * Concepts: one interface, two implementations (mock vs real) chosen by configuration.
 */

import type {
  BusinessInsight,
  ChurnPrediction,
  ClvPrediction,
  CountryRevenue,
  Customer,
  CustomerDetail,
  CustomerFilters,
  CustomerSegment,
  Forecast,
  KpiSummary,
  MLModel,
  Product,
  ProductDetail,
  ProductRecommendation,
  RecommendationPrediction,
  RiskDistribution,
  SalesPoint,
  SimulationOverrides,
  SimulationResult,
} from "./types";

/** Base URL: same-origin "/api/v1" by default; override with VITE_API_BASE_URL. */
const BASE = (import.meta.env["VITE_API_BASE_URL"] as string | undefined) ?? "/api/v1";

async function get<T>(path: string, params?: Record<string, string | undefined>): Promise<T> {
  const query = params
    ? "?" +
      new URLSearchParams(
        Object.entries(params).filter((e): e is [string, string] => e[1] !== undefined && e[1] !== ""),
      ).toString()
    : "";
  const res = await fetch(`${BASE}${path}${query}`);
  if (!res.ok) throw new Error(`API ${res.status} on ${path}`);
  return (await res.json()) as T;
}

/** GET that maps a 404 to null (the mock returns null for unknown ids). */
async function getOrNull<T>(path: string): Promise<T | null> {
  const res = await fetch(`${BASE}${path}`);
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`API ${res.status} on ${path}`);
  return (await res.json()) as T;
}

export const httpApi = {
  getKpiSummary: (days: number = 90): Promise<KpiSummary> => get("/kpis", { days: String(days) }),
  getSalesHistory: (): Promise<SalesPoint[]> => get("/sales"),
  getForecast: (horizonDays: 7 | 30): Promise<Forecast> => get(`/forecast/${horizonDays}`),
  getRevenueByCountry: (days?: number): Promise<CountryRevenue[]> =>
    get("/revenue-by-country", { days: days === undefined ? undefined : String(days) }),
  getRiskDistribution: (): Promise<RiskDistribution[]> => get("/risk-distribution"),
  getBusinessInsights: (): Promise<BusinessInsight[]> => get("/insights"),
  getSegments: (): Promise<CustomerSegment[]> => get("/segments"),
  getCustomers: (filters: CustomerFilters = {}): Promise<Customer[]> =>
    get("/customers", {
      search: filters.search,
      segment: filters.segment,
      risk: filters.risk,
      country: filters.country,
    }),
  getCustomer: (id: string): Promise<CustomerDetail | null> => getOrNull(`/customers/${encodeURIComponent(id)}`),
  getCustomerClusters: (): Promise<
    { id: string; segment: string; frequency: number; monetary: number; recencyDays: number }[]
  > => get("/customers/clusters"),
  getProducts: (days?: number): Promise<Product[]> =>
    get("/products", { days: days === undefined ? undefined : String(days) }),
  getProduct: (id: string): Promise<ProductDetail | null> => getOrNull(`/products/${encodeURIComponent(id)}`),
  getChurnPredictions: (): Promise<ChurnPrediction[]> => get("/predictions/churn"),
  getClvPredictions: (): Promise<ClvPrediction[]> => get("/predictions/clv"),
  getRecommendationPredictions: (): Promise<RecommendationPrediction[]> =>
    get("/predictions/recommendations"),
  getModels: (): Promise<MLModel[]> => get("/models"),
  getCountries: (): Promise<string[]> => get("/countries"),
  // Query keys are the model's feature names (snake_case), e.g. ?recency_days=120&spend_90d=0.
  simulate: (customerId: string | undefined, overrides: SimulationOverrides = {}): Promise<SimulationResult> =>
    get("/simulate", {
      customer_id: customerId,
      ...Object.fromEntries(Object.entries(overrides).map(([k, v]) => [k, v === undefined ? undefined : String(v)])),
    }),
};
