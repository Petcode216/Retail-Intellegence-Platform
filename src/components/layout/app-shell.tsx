import { Link, useRouterState } from "@tanstack/react-router";
import {
  Activity,
  BrainCircuit,
  ChevronRight,
  Layers,
  LayoutDashboard,
  Menu,
  Package,
  Sparkles,
  TrendingUp,
  Users,
  X,
} from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

import { USING_MOCK_DATA } from "../../lib/api";

interface NavItem {
  name: string;
  href: string;
  icon: typeof LayoutDashboard;
  badge?: string;
  description: string;
}

const NAV_ITEMS: NavItem[] = [
  {
    name: "Overview",
    href: "/",
    icon: LayoutDashboard,
    description: "Executive intelligence & KPIs",
  },
  {
    name: "Customers",
    href: "/customers",
    icon: Users,
    description: "Customer search & RFM profiles",
  },
  {
    name: "Segmentation",
    href: "/segmentation",
    icon: Layers,
    description: "Behavioral clustering & cohorts",
  },
  {
    name: "Products",
    href: "/products",
    icon: Package,
    description: "Catalog & affinity analytics",
  },
  {
    name: "Sales & Forecast",
    href: "/sales",
    icon: TrendingUp,
    description: "Historical sales & predictive horizon",
  },
  {
    name: "Predictions",
    href: "/predictions",
    icon: Sparkles,
    description: "Churn, CLV & recommendations",
  },
  {
    name: "Model Monitoring",
    href: "/monitoring",
    icon: BrainCircuit,
    badge: "MLOps",
    description: "Model health, drift & distributions",
  },
];

export function AppShell({ children }: { children: ReactNode }) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [currentTime, setCurrentTime] = useState<string>("");
  const routerState = useRouterState();
  const currentPath = routerState.location.pathname;

  useEffect(() => {
    const updateTime = () => {
      const now = new Date();
      setCurrentTime(
        now.toLocaleTimeString("en-GB", {
          hour12: false,
          timeZone: "UTC",
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
        }) + " UTC",
      );
    };
    updateTime();
    const interval = setInterval(updateTime, 1000);
    return () => clearInterval(interval);
  }, []);

  // Close mobile sidebar on route change
  useEffect(() => {
    setMobileOpen(false);
  }, [currentPath]);

  const activeItem =
    NAV_ITEMS.find((item) =>
      item.href === "/" ? currentPath === "/" : currentPath.startsWith(item.href),
    ) ?? NAV_ITEMS[0];

  return (
    <div className="flex min-h-screen bg-background text-foreground">
      {/* Mobile Overlay */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/70 backdrop-blur-sm lg:hidden"
          onClick={() => setMobileOpen(false)}
        />
      )}

      {/* Sidebar Navigation */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-72 flex-col border-r border-line bg-panel transition-transform duration-200 ease-in-out lg:static lg:translate-x-0 ${
          mobileOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        {/* Brand Header */}
        <div className="flex h-16 items-center justify-between border-b border-line px-5">
          <Link to="/" className="flex items-center gap-3 group">
            <div className="relative flex h-9 w-9 items-center justify-center rounded-lg bg-brand/10 border border-brand/30 shadow-sm transition-all group-hover:border-brand/60">
              <Activity className="h-5 w-5 text-brand animate-pulse" />
              <div className="absolute -top-1 -right-1 h-2 w-2 rounded-full bg-brand" />
            </div>
            <div>
              <div className="font-display font-bold text-sm tracking-wide text-foreground">
                RETAIL <span className="text-brand">INTEL</span>
              </div>
              <div className="label-mono text-[9px] text-muted-foreground tracking-wider">
                CONSOLE v1.0 // ML PLATFORM
              </div>
            </div>
          </Link>
          <button
            onClick={() => setMobileOpen(false)}
            className="rounded-md p-1.5 text-muted-foreground hover:bg-card hover:text-foreground lg:hidden"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* System Telemetry Pill */}
        <div className="px-4 py-3 border-b border-line/60 bg-ink/40">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <span className="relative flex h-2 w-2">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-brand opacity-75"></span>
                <span className="relative inline-flex rounded-full h-2 w-2 bg-brand"></span>
              </span>
              <span className="font-mono text-[11px] font-medium text-foreground tracking-tight">
                {USING_MOCK_DATA ? "MOCK DATA" : "LIVE API"}
              </span>
            </div>
            <span className="rounded bg-card px-1.5 py-0.5 font-mono text-[10px] text-brand border border-brand/20">
              {USING_MOCK_DATA ? "NO BACKEND" : "FASTAPI"}
            </span>
          </div>
          <div className="mt-1 flex items-center justify-between text-[10px] text-muted-foreground font-mono">
            <span>UCI ONLINE RETAIL</span>
            <span>UK / GLOBAL</span>
          </div>
        </div>

        {/* Navigation Items */}
        <div className="flex-1 overflow-y-auto px-3 py-4 space-y-1">
          <div className="px-3 pb-2 label-mono text-[10px] text-dim">Core Navigation</div>
          {NAV_ITEMS.map((item) => {
            const isActive =
              item.href === "/" ? currentPath === "/" : currentPath.startsWith(item.href);
            const Icon = item.icon;
            return (
              <Link
                key={item.href}
                to={item.href}
                className={`group flex items-center justify-between rounded-lg px-3 py-2.5 text-xs font-medium transition-all ${
                  isActive
                    ? "bg-card2 text-brand border border-brand/30 shadow-inner"
                    : "text-muted-foreground hover:bg-card hover:text-foreground border border-transparent"
                }`}
              >
                <div className="flex items-center gap-3 min-w-0">
                  <Icon
                    className={`h-4 w-4 shrink-0 transition-colors ${
                      isActive ? "text-brand" : "text-dim group-hover:text-foreground"
                    }`}
                  />
                  <div className="truncate">
                    <div className="font-medium text-foreground truncate">{item.name}</div>
                    <div className="text-[10px] text-dim truncate font-mono">{item.description}</div>
                  </div>
                </div>
                {item.badge ? (
                  <span className="rounded px-1.5 py-0.5 text-[9px] font-mono font-medium bg-brand/10 text-brand border border-brand/30">
                    {item.badge}
                  </span>
                ) : (
                  isActive && <ChevronRight className="h-3.5 w-3.5 text-brand shrink-0" />
                )}
              </Link>
            );
          })}
        </div>

        {/* Dataset Reference Footer */}
        <div className="border-t border-line p-3.5 bg-ink/30">
          <div className="rounded-lg border border-line bg-card/60 p-2.5">
            <div className="flex items-center justify-between">
              <span className="label-mono text-[9px]">DATASET</span>
              <span className="font-mono text-[10px] text-amber">541,909 TXNS</span>
            </div>
            <div className="mt-1 text-[11px] text-muted-foreground line-clamp-1">
              UCI Online Retail 2010–2011
            </div>
            <div className="mt-2 flex items-center justify-between text-[10px] font-mono text-dim pt-2 border-t border-line/40">
              <span>TARGET HORIZON</span>
              <span className="text-foreground">90 DAYS</span>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex flex-1 flex-col min-w-0 overflow-hidden">
        {/* Top Header Bar */}
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-line bg-ink/90 backdrop-blur-md px-4 sm:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setMobileOpen(true)}
              className="rounded-md border border-line p-2 text-muted-foreground hover:bg-card hover:text-foreground lg:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className="label-mono text-[10px] text-dim">SECTION //</span>
                <h1 className="font-display font-semibold text-sm sm:text-base text-foreground truncate">
                  {activeItem.name}
                </h1>
              </div>
              <p className="hidden sm:block text-[11px] text-muted-foreground font-mono truncate">
                {activeItem.description}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {/* UTC Clock */}
            <div className="hidden md:flex items-center gap-2 rounded-md border border-line bg-panel px-3 py-1.5 font-mono text-xs text-muted-foreground">
              <span className="h-1.5 w-1.5 rounded-full bg-brand" />
              <span>{currentTime || "00:00:00 UTC"}</span>
            </div>

            {/* Quick Status Pill */}
            <div className="flex items-center gap-2 rounded-md border border-line bg-panel px-3 py-1.5 text-xs font-mono">
              <span className="text-dim">ENV</span>
              <span className="text-brand font-semibold">DEV / LOCAL</span>
            </div>
          </div>
        </header>

        {/* Page Content Body */}
        <main className="flex-1 overflow-y-auto p-4 sm:p-6 lg:p-8">
          <div className="mx-auto max-w-7xl">{children}</div>
        </main>
      </div>
    </div>
  );
}
