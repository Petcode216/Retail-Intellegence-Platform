/**
 * Service layer. UI components only talk to this module.
 * Today it resolves from the mock dataset; later each function becomes a
 * fetch() against the FastAPI backend without changing any UI code.
 */

import { httpApi } from "./api-http";
import * as mock from "./mock-data";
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

/** Base URL of the future Python service. */
export const API_BASE_URL = "/api/v1";

/**
 * Mock by default (Lovable preview has no backend). Set VITE_USE_REAL_API=true to call the
 * FastAPI backend (backend/app/main.py) through ./api-http.ts instead.
 */
export const USING_MOCK_DATA = import.meta.env["VITE_USE_REAL_API"] !== "true";

const resolve = <T,>(value: T): Promise<T> => Promise.resolve(value);

const mockApi = {
  /** KPIs for the last `days` days vs the `days` before (the Overview 30D/90D/180D tabs). */
  getKpiSummary: (days: number = 90): Promise<KpiSummary> => resolve(mock.kpisForWindow(days)),

  getSalesHistory: (): Promise<SalesPoint[]> => resolve(mock.salesHistory),

  getForecast: (horizonDays: 7 | 30): Promise<Forecast> =>
    resolve(horizonDays === 7 ? mock.forecast7 : mock.forecast30),

  // `days`: last N days (Overview range tabs); omit for all time. The mock has no per-day
  // country/product data, so it ignores `days` and returns its all-time figures.
  getRevenueByCountry: (_days?: number): Promise<CountryRevenue[]> => resolve(mock.revenueByCountry),

  getRiskDistribution: (): Promise<RiskDistribution[]> => resolve(mock.riskDistribution),

  getBusinessInsights: (): Promise<BusinessInsight[]> => resolve(mock.businessInsights),

  getSegments: (): Promise<CustomerSegment[]> => resolve(mock.segments),

  getCustomers: (filters: CustomerFilters = {}): Promise<Customer[]> => {
    const search = filters.search?.trim().toLowerCase() ?? "";
    return resolve(
      mock.customers.filter((c) => {
        if (search && !`${c.id} ${c.country} ${c.segment}`.toLowerCase().includes(search))
          return false;
        if (filters.segment && filters.segment !== "All" && c.segment !== filters.segment)
          return false;
        if (filters.risk && filters.risk !== "All" && c.riskLevel !== filters.risk) return false;
        if (filters.country && filters.country !== "All" && c.country !== filters.country)
          return false;
        return true;
      }),
    );
  },

  getCustomer: (id: string): Promise<CustomerDetail | null> =>
    resolve(mock.buildCustomerDetail(id) ?? null),

  getCustomerClusters: (): Promise<
    { id: string; segment: string; frequency: number; monetary: number; recencyDays: number }[]
  > =>
    resolve(
      mock.customers.map((c) => ({
        id: c.id,
        segment: c.segment,
        frequency: c.frequency,
        monetary: c.monetary,
        recencyDays: c.recencyDays,
      })),
    ),

  getProducts: (_days?: number): Promise<Product[]> => resolve(mock.products),

  getProduct: (id: string): Promise<ProductDetail | null> =>
    resolve(mock.buildProductDetail(id) ?? null),

  getChurnPredictions: (): Promise<ChurnPrediction[]> => resolve(mock.churnPredictions),

  getClvPredictions: (): Promise<ClvPrediction[]> => resolve(mock.clvPredictions),

  getRecommendationPredictions: (): Promise<RecommendationPrediction[]> =>
    resolve(mock.recommendationPredictions),

  getModels: (): Promise<MLModel[]> => resolve(mock.models),

  getCountries: (): Promise<string[]> => resolve(mock.COUNTRIES.map((c) => c.country)),

  /** What-if: re-score one customer with some inputs moved (mock: illustrative formula). */
  simulate: (customerId: string | undefined, overrides: SimulationOverrides = {}): Promise<SimulationResult> =>
    resolve(mock.simulate(customerId, overrides)),
};

/** The service object every query uses: same shape either way, implementation by config. */
export const api: typeof mockApi = USING_MOCK_DATA ? mockApi : httpApi;
