import { keepPreviousData, queryOptions } from "@tanstack/react-query";

import { api } from "./api";
import type { CustomerFilters, SimulationOverrides } from "./types";

export const qk = {
  // `days` is part of the key: 30D / 90D / 180D are three cache entries, so switching back is instant.
  kpis: (days: number = 90) =>
    queryOptions({ queryKey: ["kpis", days], queryFn: () => api.getKpiSummary(days) }),
  sales: () => queryOptions({ queryKey: ["sales"], queryFn: () => api.getSalesHistory() }),
  forecast: (h: 7 | 30) =>
    queryOptions({ queryKey: ["forecast", h], queryFn: () => api.getForecast(h) }),
  // Optional `days` window: "all" and each window are separate cache entries.
  countries: (days?: number) =>
    queryOptions({
      queryKey: ["revenue-by-country", days ?? "all"],
      queryFn: () => api.getRevenueByCountry(days),
    }),
  risk: () => queryOptions({ queryKey: ["risk"], queryFn: () => api.getRiskDistribution() }),
  insights: () => queryOptions({ queryKey: ["insights"], queryFn: () => api.getBusinessInsights() }),
  segments: () => queryOptions({ queryKey: ["segments"], queryFn: () => api.getSegments() }),
  customers: (filters: CustomerFilters = {}) =>
    queryOptions({ queryKey: ["customers", filters], queryFn: () => api.getCustomers(filters) }),
  customer: (id: string) =>
    queryOptions({ queryKey: ["customer", id], queryFn: () => api.getCustomer(id) }),
  clusters: () => queryOptions({ queryKey: ["clusters"], queryFn: () => api.getCustomerClusters() }),
  products: (days?: number) =>
    queryOptions({ queryKey: ["products", days ?? "all"], queryFn: () => api.getProducts(days) }),
  product: (id: string) =>
    queryOptions({ queryKey: ["product", id], queryFn: () => api.getProduct(id) }),
  churn: () => queryOptions({ queryKey: ["churn"], queryFn: () => api.getChurnPredictions() }),
  clv: () => queryOptions({ queryKey: ["clv"], queryFn: () => api.getClvPredictions() }),
  recommendations: () =>
    queryOptions({ queryKey: ["recs"], queryFn: () => api.getRecommendationPredictions() }),
  models: () => queryOptions({ queryKey: ["models"], queryFn: () => api.getModels() }),
  // keepPreviousData: while a new what-if is computing, keep showing the last answer instead of
  // flashing an empty state on every slider tick.
  simulate: (customerId: string | undefined, overrides: SimulationOverrides) =>
    queryOptions({
      queryKey: ["simulate", customerId ?? "default", overrides],
      queryFn: () => api.simulate(customerId, overrides),
      placeholderData: keepPreviousData,
    }),
  countryList: () =>
    queryOptions({ queryKey: ["country-list"], queryFn: () => api.getCountries() }),
};
