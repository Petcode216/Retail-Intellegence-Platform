/**
 * Domain types for the Retail Intelligence Platform.
 * These mirror the shape the future FastAPI/ML backend will return.
 */

export type SegmentName =
  | "Champions"
  | "Loyal Customers"
  | "Potential Loyalists"
  | "New Customers"
  | "At Risk"
  | "Lost Customers";

export type RiskLevel = "Low" | "Medium" | "High";

export interface CustomerSegment {
  id: string;
  name: SegmentName;
  description: string;
  customerCount: number;
  avgRevenue: number;
  avgRecencyDays: number;
  avgFrequency: number;
  avgMonetary: number;
  share: number;
  color: string;
}

export interface Customer {
  id: string;
  country: string;
  segment: SegmentName;
  recencyDays: number;
  frequency: number;
  monetary: number;
  avgOrderValue: number;
  totalProducts: number;
  lastPurchase: string;
  firstPurchase: string;
  churnProbability: number;
  riskLevel: RiskLevel;
  predictedValue90d: number;
}

export interface CustomerOrder {
  invoiceNo: string;
  date: string;
  items: number;
  amount: number;
  topProduct: string;
}

export interface CustomerTimePoint {
  month: string;
  spend: number;
  orders: number;
}

export interface CustomerDetail extends Customer {
  timeline: CustomerTimePoint[];
  orders: CustomerOrder[];
  behavior: string[];
  riskFactors: { label: string; weight: number; note: string }[];
  recommendations: ProductRecommendation[];
  clusterX: number;
  clusterY: number;
}

export interface Product {
  id: string;
  stockCode: string;
  description: string;
  category: string;
  unitPrice: number;
  quantitySold: number;
  revenue: number;
  customerCount: number;
  popularity: number;
  trendPct: number;
}

export interface ProductDetail extends Product {
  salesHistory: { month: string; revenue: number; quantity: number }[];
  relatedProducts: { id: string; description: string; affinity: number }[];
  boughtTogether: { id: string; description: string; support: number }[];
  recommendationScore: number;
}

export interface SalesPoint {
  date: string;
  revenue: number;
  orders: number;
  quantity: number;
  avgOrderValue: number;
}

export interface ForecastPoint {
  date: string;
  predictedRevenue: number;
  lower: number;
  upper: number;
}

export interface Forecast {
  horizonDays: number;
  generatedAt: string;
  totalPredictedRevenue: number;
  confidence: number;
  points: ForecastPoint[];
}

/**
 * Prediction rows carry the customer context their tables show. The Predictions page used to
 * look it up in the paginated customer list (200 rows), so rows outside that page rendered
 * "Unknown" / "—". Mirrors backend/app/schemas.py (contract test: tests/test_api.py).
 */
export interface ChurnPrediction {
  customerId: string;
  churnProbability: number;
  riskLevel: RiskLevel;
  predictedAt: string;
  segment: SegmentName;
  country: string;
  recencyDays: number;
  /** Lifetime spend (£). */
  monetary: number;
}

export interface ClvPrediction {
  customerId: string;
  predictedValue: number;
  horizonDays: number;
  segment: SegmentName;
  country: string;
  /** Lifetime spend (£). */
  monetary: number;
}

export interface ProductRecommendation {
  customerId: string;
  productId: string;
  productDescription: string;
  /** Item-CF score: sum of cosine similarities to the customer's past items. Unbounded (often > 1),
   *  so it is NOT a probability or a "% match"; compare it only within one customer's list. */
  score: number;
}

/** A row of /predictions/recommendations: the customer's top pick plus their segment. */
export interface RecommendationPrediction extends ProductRecommendation {
  segment: SegmentName;
}

export interface ModelMetric {
  /** Stable id from the API (e.g. "test_roc_auc"); look metrics up by this, not by label. */
  key?: string;
  label: string;
  value: number;
  format: "ratio" | "currency" | "percent" | "number";
  target?: number;
}

export interface MLModel {
  id: string;
  name: string;
  version: string;
  algorithm: string;
  /** "Not monitored" = no drift report for this model (D36): nothing was checked. */
  status: "Healthy" | "Degraded" | "Training" | "Not monitored";
  lastTrained: string;
  predictionCount: number;
  inferenceLatencyMs: number;
  metrics: ModelMetric[];
  performanceTrend: { period: string; value: number }[];
  drift: { feature: string; psi: number; status: "Stable" | "Watch" | "Drifting" }[];
  predictionDistribution: { bucket: string; count: number }[];
}

export interface KpiSummary {
  totalRevenue: number;
  totalOrders: number;
  totalCustomers: number;
  avgOrderValue: number;
  revenueChangePct: number;
  ordersChangePct: number;
  customersChangePct: number;
  aovChangePct: number;
}

export interface CountryRevenue {
  country: string;
  code: string;
  revenue: number;
}

export interface RiskDistribution {
  level: RiskLevel;
  count: number;
  share: number;
  /** Lifetime spend (£) of ALL customers in the band, summed by the API (not from a UI page). */
  lifetimeSpend: number;
}

export interface BusinessInsight {
  kind: "Opportunity" | "Watch" | "Risk";
  text: string;
}

export interface CustomerFilters {
  search?: string;
  segment?: SegmentName | "All";
  risk?: RiskLevel | "All";
  country?: string | "All";
}

/**
 * What-if simulator (D31). The backend re-scores ONE real customer with the production churn
 * and CLV models after some inputs are moved; inputs not moved keep that customer's values.
 * Mirrors backend/app/schemas.py SimulationResult (checked by tests/test_api.py).
 */
export type SimDriverKey = "recency_days" | "n_invoices_90d" | "spend_90d" | "aov";

/** Moved inputs only: omitted keys fall back to the customer's own value. */
export type SimulationOverrides = Partial<Record<SimDriverKey, number>>;

export interface SimulationDriver {
  key: SimDriverKey;
  label: string;
  value: number;
  baselineValue: number;
  min: number;
  max: number;
  step: number;
}

export interface SimulationResult {
  customerId: string;
  segment: SegmentName;
  churnProbability: number;
  riskLevel: RiskLevel;
  predictedValue90d: number;
  baselineChurnProbability: number;
  baselinePredictedValue90d: number;
  drivers: SimulationDriver[];
  /** True when a moved input is outside the 1st-99th percentile the model trained on. */
  extrapolated: boolean;
}
