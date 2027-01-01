"""Dark-Mode Interactive Long-Only Rolling 2-Week Factor Screener & Observatory UI."""

from __future__ import annotations

import json
from typing import Any, Optional


_UI_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>QuantTrading · 2-Week Long-Only Rolling Factor Screener</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    :root {
      color-scheme: dark;
      --bg-canvas: #080c14;
      --bg-surface: #0f172a;
      --bg-elevated: #141f35;
      --bg-hover: #1b2944;
      --border-subtle: #1e293b;
      --text-primary: #f1f5f9;
    }
    html, body {
      background-color: var(--bg-canvas);
      color: var(--text-primary);
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      margin: 0;
      padding: 0;
    }
    .font-mono-num {
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-variant-numeric: tabular-nums;
    }
    .card {
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: 0.75rem;
    }
    .card-elev {
      background: var(--bg-elevated);
      border: 1px solid var(--border-subtle);
      border-radius: 0.625rem;
    }
    .row-click { transition: background-color 0.12s ease; cursor: pointer; }
    .row-click:hover { background-color: var(--bg-hover); }
    input[type="range"] { accent-color: #38bdf8; }
    select, input[type="text"], input[type="number"] {
      background-color: #0b1220;
      border: 1px solid #26354d;
      color: #f1f5f9;
      border-radius: 0.45rem;
      padding: 0.35rem 0.55rem;
      font-size: 0.78rem;
      outline: none;
    }
    select:focus, input[type="text"]:focus, input[type="number"]:focus { border-color: #38bdf8; }
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: #080c14; }
    ::-webkit-scrollbar-thumb { background: #26354d; border-radius: 4px; }
    @keyframes pulseDot {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.45; transform: scale(0.85); }
    }
    .live-dot { animation: pulseDot 1.8s ease-in-out infinite; }
  </style>
</head>
<body class="min-h-screen antialiased">
  <div class="max-w-[1560px] mx-auto px-3 sm:px-5 py-4 space-y-4">

    <!-- Top Live Header -->
    <header class="card p-4 space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div class="space-y-1 min-w-0">
          <div class="flex flex-wrap items-center gap-2">
            <h1 class="text-lg sm:text-xl font-bold tracking-tight text-slate-100">
              2-Week Long-Only Rolling Factor Screener
            </h1>
            <span id="badge-live" class="inline-flex items-center gap-1.5 text-xs font-mono-num px-2.5 py-0.5 rounded-full bg-emerald-950/80 text-emerald-300 border border-emerald-700/60">
              <span class="w-2 h-2 rounded-full bg-emerald-400 live-dot"></span>
              <span id="badge-live-text">CONNECTING...</span>
            </span>
            <span class="inline-flex items-center text-xs font-mono-num px-2.5 py-0.5 rounded-full bg-sky-950/80 text-sky-300 border border-sky-700/50">
              LONG-ONLY · 0% MARGIN
            </span>
            <span class="inline-flex items-center text-xs font-mono-num px-2.5 py-0.5 rounded-full bg-amber-950/70 text-amber-300 border border-amber-700/50">
              MIN 10 CAL DAYS · MAX 5 ADDS / 20 POS
            </span>
            <span id="badge-regime" class="inline-flex items-center text-xs font-mono-num px-2.5 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-700">
              REGIME: -
            </span>
          </div>
          <div class="text-xs font-mono-num text-slate-400 flex flex-wrap items-center gap-x-4 gap-y-1">
            <span>Signal Close: <strong id="lbl-asof" class="text-slate-200">-</strong> (16:00 ET)</span>
            <span>New Adds Entry: <strong id="lbl-exec" class="text-emerald-300">-</strong></span>
            <span>10 Cal-Day Exit Eligible: <strong id="lbl-exit" class="text-amber-300">-</strong></span>
            <span>Data Version: <strong id="lbl-ver" class="text-slate-300">v-</strong></span>
          </div>
        </div>

        <div class="flex flex-wrap items-center gap-2">
          <select id="sel-model" class="font-mono-num min-w-[225px]" title="Select Derived Factor Model"></select>
          <div class="inline-flex items-center gap-1">
            <button id="btn-prev-date" class="px-2.5 py-1.5 text-xs rounded-md bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200">&larr;</button>
            <select id="sel-date" class="font-mono-num"></select>
            <button id="btn-next-date" class="px-2.5 py-1.5 text-xs rounded-md bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200">&rarr;</button>
            <button id="btn-latest-date" class="px-2.5 py-1.5 text-xs rounded-md bg-sky-950/80 hover:bg-sky-900 border border-sky-700/60 text-sky-300 font-medium">Latest</button>
          </div>
          <button id="btn-toggle-studio" class="px-3 py-1.5 text-xs rounded-md bg-purple-950/80 hover:bg-purple-900 border border-purple-700/60 text-purple-200 font-semibold">
            Manual Factor Rebalance Studio
          </button>
          <button id="btn-refresh" class="px-3 py-1.5 text-xs rounded-md bg-slate-800 hover:bg-slate-700 border border-slate-600 text-slate-200 font-medium">
            Rescan
          </button>
        </div>
      </div>

      <!-- Interactive Rolling Book Controls Row -->
      <div class="pt-3 border-t border-slate-800 grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3 items-end">
        <div>
          <div class="flex justify-between text-xs text-slate-400 mb-1">
            <span>Max Book</span>
            <span id="val-max-pos" class="font-mono-num text-emerald-400 font-semibold">20</span>
          </div>
          <input id="inp-max-pos" type="range" min="5" max="25" value="20" class="w-full" />
        </div>
        <div>
          <div class="flex justify-between text-xs text-slate-400 mb-1">
            <span>Max Adds</span>
            <span id="val-max-adds" class="font-mono-num text-sky-400 font-semibold">5</span>
          </div>
          <input id="inp-max-adds" type="range" min="1" max="10" value="5" class="w-full" />
        </div>
        <div>
          <label class="block text-xs text-slate-400 mb-1">Account Capital ($)</label>
          <input id="inp-capital" type="number" step="10000" min="5000" value="100000" class="w-full font-mono-num" />
        </div>
        <div>
          <label class="block text-xs text-slate-400 mb-1">Cash / Beta Mode</label>
          <select id="sel-mode" class="w-full">
            <option value="dynamic_beta_cash">Dynamic Beta + T-Bill Cash</option>
            <option value="fully_invested">100% Fully Invested (0 Margin)</option>
          </select>
        </div>
        <div>
          <label class="block text-xs text-slate-400 mb-1">Entry Signal Hurdle</label>
          <select id="sel-z-floor" class="w-full font-mono-num">
            <option value="0.50">&ge; +0.50&sigma; (Broad)</option>
            <option value="0.85" selected>&ge; +0.85&sigma; (Balanced)</option>
            <option value="1.20">&ge; +1.20&sigma; (High Conv.)</option>
            <option value="1.50">&ge; +1.50&sigma; (Strict)</option>
          </select>
        </div>
        <div>
          <label class="block text-xs text-slate-400 mb-1">Sector Filter</label>
          <select id="sel-sector" class="w-full"></select>
        </div>
        <div>
          <label class="block text-xs text-slate-400 mb-1">Sec Cap · MDV · Tail</label>
          <div class="flex gap-1">
            <select id="sel-sec-cap" class="w-1/3 font-mono-num px-1" title="Max names per sector">
              <option value="2">2/s</option>
              <option value="3">3/s</option>
              <option value="4" selected>4/s</option>
              <option value="10">All</option>
            </select>
            <input id="inp-min-mdv" type="number" min="0" step="5" value="15" class="w-1/3 font-mono-num px-1" title="Min 63d MDV ($M)" />
            <select id="sel-tail-cap" class="w-1/3 font-mono-num px-1" title="Max 2-Week Downside CVaR95 (%)">
              <option value="100" selected>Any</option>
              <option value="12">&le;12%</option>
              <option value="18">&le;18%</option>
              <option value="25">&le;25%</option>
              <option value="35">&le;35%</option>
            </select>
          </div>
        </div>
        <div>
          <label class="block text-xs text-slate-400 mb-1">Search Ticker</label>
          <input id="inp-search" type="text" placeholder="e.g. NVDA, JPM..." class="w-full font-mono-num uppercase" />
        </div>
      </div>

      <!-- Collapsible Manual Signal & Factor Rotation Rebalance Studio -->
      <div id="studio-panel" class="hidden pt-3 border-t border-purple-800/50 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 class="text-xs font-bold uppercase tracking-wider text-purple-300">Manual Signal &amp; Factor Rotation Rebalance Studio</h3>
            <p class="text-xs text-slate-400">Manually re-weight signal sleeves or dial down a style factor if you expect it to rotate out—immediately recalculates today's exits, adds, and accrued exposures.</p>
          </div>
          <div class="flex flex-wrap items-center gap-2">
            <button id="btn-preset-resilient" class="px-2.5 py-1 text-xs rounded bg-emerald-950/80 hover:bg-emerald-900 text-emerald-300 border border-emerald-700/60 font-medium">
              Preset: Rotation-Resilient (Accruals + Quality-Value)
            </button>
            <button id="btn-preset-reset" class="px-2.5 py-1 text-xs rounded bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-600">
              Reset to Model Auto
            </button>
          </div>
        </div>
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div class="card-elev p-3 space-y-2.5">
            <div class="text-xs font-semibold text-sky-300">1. Signal Sleeve Weights (0% – 100%)</div>
            <div id="studio-sleeve-sliders" class="space-y-2"></div>
          </div>
          <div class="card-elev p-3 space-y-2.5">
            <div class="text-xs font-semibold text-amber-300">2. Manual Factor Rotation Tilt (-100% Rotate Out &larr; 0 &rarr; +100% Lean In)</div>
            <div id="studio-factor-sliders" class="grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-2"></div>
          </div>
        </div>
      </div>
    </header>

    <!-- Portfolio 2-Week Risk & Rolling Status KPI Strip -->
    <section class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
      <div class="card p-3">
        <div class="text-xs text-slate-400">Active Rolling Book</div>
        <div id="kpi-pos" class="text-lg font-mono-num font-bold mt-0.5 text-slate-100">-</div>
        <div id="kpi-pos-sub" class="text-xs font-mono-num text-slate-400 mt-0.5">-</div>
      </div>
      <div class="card p-3">
        <div class="text-xs text-slate-400">Today's New Deploy (Cap)</div>
        <div id="kpi-actions" class="text-lg font-mono-num font-bold mt-0.5 text-emerald-400">-</div>
        <div id="kpi-actions-sub" class="text-xs font-mono-num text-slate-400 mt-0.5">-</div>
      </div>
      <div class="card p-3">
        <div class="text-xs text-slate-400">Book Value / Cash Reserve</div>
        <div id="kpi-invested" class="text-lg font-mono-num font-bold mt-0.5 text-sky-300">-</div>
        <div id="kpi-invested-sub" class="text-xs font-mono-num text-slate-400 mt-0.5">0% Margin · Frozen Shares</div>
      </div>
      <div class="card p-3">
        <div class="text-xs text-slate-400">Book Beta &amp; Top Sector</div>
        <div id="kpi-beta" class="text-lg font-mono-num font-bold mt-0.5 text-slate-100">-</div>
        <div id="kpi-beta-sub" class="text-xs font-mono-num text-slate-400 mt-0.5">-</div>
      </div>
      <div class="card p-3">
        <div class="text-xs text-slate-400">2W Expected Alpha / Vol</div>
        <div id="kpi-alpha" class="text-lg font-mono-num font-bold mt-0.5 text-emerald-400">-</div>
        <div id="kpi-vol-sub" class="text-xs font-mono-num text-amber-300 mt-0.5">-</div>
      </div>
      <div class="card p-3">
        <div class="text-xs text-slate-400">Factor Model Health</div>
        <div id="kpi-health" class="text-lg font-mono-num font-bold mt-0.5 text-slate-100">-</div>
        <div id="kpi-health-sub" class="text-xs font-mono-num text-slate-400 mt-0.5">-</div>
      </div>
    </section>

    <!-- Navigation Tabs + Export CSV -->
    <div class="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
      <div class="flex items-center gap-2 overflow-x-auto whitespace-nowrap">
        <button data-tab="blotter" class="tab-btn px-3.5 py-1.5 text-xs font-semibold rounded-md bg-sky-500/20 text-sky-300 border border-sky-500/40">
          Rolling 2-Week Book &amp; Accrued Factors
        </button>
        <button data-tab="screener" class="tab-btn px-3.5 py-1.5 text-xs font-semibold rounded-md bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200">
          Full Long Screener (Top 120)
        </button>
        <button data-tab="observatory" class="tab-btn px-3.5 py-1.5 text-xs font-semibold rounded-md bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200">
          Observatory (2W Vintage &amp; Regime Rotation)
        </button>
        <button data-tab="glossary" class="tab-btn px-3.5 py-1.5 text-xs font-semibold rounded-md bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200">
          Signal &amp; Factor Guide
        </button>
      </div>
      <div class="flex items-center gap-2">
        <span class="text-xs text-slate-400 hidden sm:inline">Click any ticker row for full Stage-1 &amp; RMT factor attribution</span>
        <button id="btn-export-csv" class="px-3 py-1.5 text-xs font-medium rounded-md bg-emerald-950/80 hover:bg-emerald-900 text-emerald-300 border border-emerald-700/60">
          Export Rolling Book CSV
        </button>
      </div>
    </div>

    <!-- TAB 1: ROLLING LONG-ONLY 2-WEEK BOOK & ACCRUED FACTOR/INDUSTRY/THEME EXPOSURES -->
    <main id="tab-blotter" class="space-y-4">
      <!-- 3-Column Accrued Book Exposure Panel -->
      <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div class="card p-3.5 space-y-2.5">
          <div class="flex items-center justify-between">
            <h3 class="text-xs font-bold uppercase tracking-wider text-emerald-300">Accrued Industry / Sector Lean</h3>
            <span id="lbl-sec-alert" class="text-[11px] font-mono-num"></span>
          </div>
          <div id="accrued-sectors" class="space-y-1.5"></div>
        </div>
        <div class="card p-3.5 space-y-2.5">
          <div class="flex items-center justify-between">
            <h3 class="text-xs font-bold uppercase tracking-wider text-sky-300">Accrued Style Factor Tilts (w&prime;B)</h3>
            <span class="text-[11px] font-mono-num text-slate-500">Portfolio &sigma;-exposure</span>
          </div>
          <div id="accrued-styles" class="space-y-1.5"></div>
        </div>
        <div class="card p-3.5 space-y-2.5">
          <div class="flex items-center justify-between">
            <h3 class="text-xs font-bold uppercase tracking-wider text-purple-300">Accrued RMT Latent Themes (w&prime;z<sub>RMT</sub>)</h3>
            <span class="text-[11px] font-mono-num text-slate-500">Standardized &sigma;-exposure</span>
          </div>
          <div id="accrued-themes" class="space-y-2"></div>
        </div>
      </div>

      <!-- Today's Eligible Exits Banner (15:40 ET) -->
      <div id="exits-card" class="hidden card border-amber-700/60 bg-amber-950/15 overflow-hidden">
        <div class="px-4 py-2.5 border-b border-amber-800/50 flex items-center justify-between">
          <div class="flex items-center gap-2">
            <span class="w-2.5 h-2.5 rounded-sm bg-amber-400"></span>
            <h2 class="text-xs sm:text-sm font-bold text-amber-300">Eligible Exits Today (Sell at 15:40 ET · Held &ge; 10 Calendar Days &amp; Weakest / Displaced)</h2>
          </div>
          <span id="lbl-exits-count" class="text-xs font-mono-num text-amber-300"></span>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-left border-collapse text-xs">
            <thead>
              <tr class="border-b border-amber-900/50 text-slate-400 uppercase text-[11px]">
                <th class="py-2 px-3">Order / Shares</th>
                <th class="py-2 px-3">Ticker / Sector</th>
                <th class="py-2 px-2">Entry Date</th>
                <th class="py-2 px-2 text-right">Days Held</th>
                <th class="py-2 px-2 text-right">Entry &rarr; Exit ($)</th>
                <th class="py-2 px-2 text-right">Realized PnL</th>
                <th class="py-2 px-2 text-right">Current Z</th>
                <th class="py-2 px-3">Exit Reason</th>
              </tr>
            </thead>
            <tbody id="tbl-exits" class="divide-y divide-slate-800/70"></tbody>
          </table>
        </div>
      </div>

      <!-- Active Long-Only Rolling Book Table -->
      <div class="card overflow-hidden">
        <div class="px-4 py-3 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2 bg-emerald-950/15">
          <div class="flex items-center gap-2">
            <span class="w-2.5 h-2.5 rounded-sm bg-emerald-400"></span>
            <h2 class="text-sm font-bold text-emerald-300">Active Long-Only Rolling Book (New Adds at 09:40 ET + Staggered 10 Cal-Day Holdings)</h2>
          </div>
          <span id="lbl-book-summary" class="text-xs font-mono-num text-emerald-300/90">-</span>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-left border-collapse text-xs">
            <thead>
              <tr class="border-b border-slate-800 text-slate-400 uppercase text-[11px]">
                <th class="py-2.5 px-3">Status &amp; Hold Lock</th>
                <th class="py-2.5 px-3">Ticker / Sector / Gap Guard</th>
                <th class="py-2.5 px-2 text-right">Order / Frozen Shares</th>
                <th class="py-2.5 px-2 text-right">Entry Cost &rarr; Cur Val ($)</th>
                <th class="py-2.5 px-2 text-right">Entry Date &amp; PnL</th>
                <th class="py-2.5 px-2 text-right">Conv. Z / 2W Alpha</th>
                <th class="py-2.5 px-2 text-right">2W Up / Tail (R/R)</th>
                <th class="py-2.5 px-3">Primary Signal Drivers</th>
              </tr>
            </thead>
            <tbody id="tbl-positions" class="divide-y divide-slate-800/70"></tbody>
          </table>
        </div>
      </div>
    </main>

    <!-- TAB 2: FULL LONG SCREENER -->
    <section id="tab-screener" class="hidden card overflow-hidden">
      <div class="px-4 py-3 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 class="text-sm font-bold text-slate-100">Filtered Long-Only Universe Screener (Top 120 Candidates)</h2>
          <p class="text-xs text-slate-400">Sorted by your active signal weights &amp; manual factor rotation overrides. Click any column header to sort or click a row to inspect factor loadings.</p>
        </div>
        <span id="lbl-screener-count" class="text-xs font-mono-num text-slate-400"></span>
      </div>
      <div class="overflow-x-auto max-h-[680px] overflow-y-auto">
        <table class="w-full text-left border-collapse text-xs">
          <thead class="sticky top-0 bg-slate-900 z-10 border-b border-slate-700 text-slate-300 uppercase text-[11px]">
            <tr>
              <th class="py-2.5 px-3 cursor-pointer" data-sort="ticker">Ticker</th>
              <th class="py-2.5 px-2 cursor-pointer" data-sort="sector">Sector</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="z_score">Conviction Z</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="alpha_2w_bps">2W Alpha (bps)</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="upside_p90_2w_pct">2W Up (P90)</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="downside_cvar95_2w_pct">2W Tail (CVaR95)</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="asymmetry_ratio">Up/Tail</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="market_beta">Beta</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="raw_close">Price</th>
              <th class="py-2.5 px-2 text-right cursor-pointer" data-sort="mdv_m">MDV ($M)</th>
              <th class="py-2.5 px-3">Top Signal Drivers</th>
            </tr>
          </thead>
          <tbody id="tbl-screener" class="divide-y divide-slate-800/70"></tbody>
        </table>
      </div>
    </section>

    <!-- TAB 3: OBSERVATORY (2W VINTAGE REALIZED AUDIT + REGIME ROTATION SCORECARD + CHARTS) -->
    <section id="tab-observatory" class="hidden space-y-4">
      <!-- 4-Week Animated RMT Groupings vs. Audited Internal DBSCAN Return Clusters -->
      <div class="card p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-2.5">
          <div>
            <h2 class="text-sm font-bold text-slate-100">4-Week Cluster Evolution: RMT Latent Groupings vs. Audited DBSCAN Return Clusters</h2>
            <p id="evo-subtitle" class="text-xs font-mono-num text-slate-400 mt-0.5">Matched 2D cluster geometry with shaded group envelopes · White rings &amp; trails = your active book</p>
          </div>
          <div class="flex flex-wrap items-center gap-2">
            <div class="inline-flex rounded-md border border-slate-700 overflow-hidden text-xs">
              <button id="btn-evo-rmt" class="px-2.5 py-1 bg-purple-500/25 text-purple-200 font-semibold">View: RMT Latent Groups</button>
              <button id="btn-evo-ret" class="px-2.5 py-1 bg-slate-900 text-slate-400 hover:text-slate-200">View: DBSCAN Return Groups</button>
            </div>
            <button id="btn-evo-play" class="px-3 py-1 text-xs font-semibold rounded-md bg-sky-600/25 hover:bg-sky-600/40 text-sky-200 border border-sky-500/50">
              &#9654; Play 4W
            </button>
          </div>
        </div>

        <div class="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
          <div class="xl:col-span-8 space-y-2">
            <div class="relative">
              <canvas id="cv-cluster-evo" class="w-full h-[380px] rounded-lg bg-[#070b13] border border-slate-800/80"></canvas>
              <div id="evo-tooltip" class="hidden pointer-events-none absolute z-20 px-2.5 py-1.5 rounded bg-slate-950/95 border border-slate-700 text-[11px] font-mono-num text-slate-200 shadow-lg"></div>
            </div>
            <div class="flex flex-wrap items-center gap-3 px-1">
              <span id="evo-frame-label" class="text-xs font-mono-num font-bold text-sky-300 min-w-[125px]">-</span>
              <input id="inp-evo-week" type="range" min="0" max="4" step="0.02" value="4" class="flex-1" />
              <div id="evo-week-pills" class="flex items-center gap-1 text-[11px] font-mono-num"></div>
            </div>
          </div>
          <div class="xl:col-span-4 space-y-2.5">
            <div class="card-elev p-3 space-y-2">
              <div class="flex items-center justify-between">
                <span class="text-xs font-bold text-slate-200">Color Legend &amp; Book Crowding</span>
                <span id="evo-legend-mode" class="text-[10px] font-mono-num text-purple-300">RMT Space</span>
              </div>
              <div id="evo-group-legend" class="space-y-1.5 max-h-[175px] overflow-y-auto pr-1"></div>
            </div>
            <div class="card-elev p-3 space-y-1.5">
              <div class="flex items-center justify-between">
                <span class="text-xs font-bold text-amber-300">Cluster Migrations This Week</span>
                <span class="text-[10px] font-mono-num text-slate-400">Why colors change</span>
              </div>
              <div id="evo-migrations" class="space-y-1 max-h-[95px] overflow-y-auto text-[11px] font-mono-num"></div>
            </div>
            <div id="evo-metrics" class="grid grid-cols-2 gap-2 text-xs"></div>
          </div>
        </div>
      </div>

      <div class="card p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2.5">
          <div>
            <h2 class="text-sm font-bold text-slate-100">2-Weeks-Ago Long-Only Vintage Realized Audit</h2>
            <p id="vint-subtitle" class="text-xs font-mono-num text-slate-400 mt-0.5">-</p>
          </div>
          <div id="vint-kpis" class="flex flex-wrap gap-2 text-xs font-mono-num"></div>
        </div>
        <div class="grid grid-cols-1 xl:grid-cols-12 gap-4">
          <div class="xl:col-span-5">
            <canvas id="cv-vintage" class="w-full h-[270px]"></canvas>
          </div>
          <div class="xl:col-span-7 overflow-x-auto max-h-[270px] overflow-y-auto">
            <table class="w-full text-left border-collapse text-xs">
              <thead class="sticky top-0 bg-slate-900 border-b border-slate-700 text-slate-400 uppercase text-[11px]">
                <tr>
                  <th class="py-2 px-2">Ticker</th>
                  <th class="py-2 px-2 text-right">Wt %</th>
                  <th class="py-2 px-2 text-right">Entry &rarr; Now</th>
                  <th class="py-2 px-2 text-right">Realized %</th>
                  <th class="py-2 px-2 text-right">PnL (bps / $)</th>
                  <th class="py-2 px-2 text-right">MAE %</th>
                  <th class="py-2 px-2 text-center">Hit</th>
                </tr>
              </thead>
              <tbody id="tbl-vintage" class="divide-y divide-slate-800/70"></tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="card p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2.5">
          <div>
            <h2 class="text-sm font-bold text-slate-100">Factor-Rotation &amp; Regime-Change Resilience Scorecard</h2>
            <p id="reg-subtitle" class="text-xs font-mono-num text-slate-400 mt-0.5">-</p>
          </div>
          <div id="reg-current-pill" class="text-xs font-mono-num"></div>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-left border-collapse text-xs">
            <thead>
              <tr class="border-b border-slate-800 text-slate-400 uppercase text-[11px]">
                <th class="py-2 px-3">Strategy / Signal Sleeve</th>
                <th class="py-2 px-2">Type</th>
                <th class="py-2 px-2 text-right">Stable Regime (Ret / SR)</th>
                <th class="py-2 px-2 text-right">Moderate Rotation (Ret / SR)</th>
                <th class="py-2 px-2 text-right text-amber-300">High Rotation / Regime Shift (Ret / SR)</th>
                <th class="py-2 px-3 text-right">Rotation Resilience (&Delta;SR)</th>
              </tr>
            </thead>
            <tbody id="tbl-regime" class="divide-y divide-slate-800/70"></tbody>
          </table>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="card p-4 space-y-2">
          <div class="flex items-center justify-between">
            <h3 class="text-sm font-bold text-slate-100">Out-of-Sample Geometric Compounding / PnL</h3>
            <span id="obs-oos-kpi" class="text-xs font-mono-num text-slate-400"></span>
          </div>
          <canvas id="cv-oos" class="w-full h-[260px]"></canvas>
        </div>
        <div class="card p-4 space-y-2">
          <div class="flex items-center justify-between">
            <h3 class="text-sm font-bold text-slate-100">Standalone Signal Sleeves (Cumulative Net %)</h3>
            <span class="text-xs font-mono-num text-slate-400">VWAP t+1</span>
          </div>
          <canvas id="cv-sleeves" class="w-full h-[260px]"></canvas>
        </div>
        <div class="card p-4 space-y-2">
          <div class="flex items-center justify-between">
            <h3 class="text-sm font-bold text-slate-100">Dynamic Beta Lean &amp; Factor Cosine Stability</h3>
            <span class="text-xs font-mono-num text-slate-400">Weekly Rebalance History</span>
          </div>
          <canvas id="cv-stability" class="w-full h-[250px]"></canvas>
        </div>
        <div class="card p-4 space-y-2">
          <div class="flex items-center justify-between">
            <h3 class="text-sm font-bold text-slate-100">RMT Correlation Eigenvalue Spectrum (Snapshot)</h3>
            <span id="obs-spec-kpi" class="text-xs font-mono-num text-slate-400"></span>
          </div>
          <canvas id="cv-spectrum" class="w-full h-[250px]"></canvas>
        </div>
      </div>
    </section>

    <!-- TAB 4: SIGNAL & FACTOR GLOSSARY -->
    <section id="tab-glossary" class="hidden grid grid-cols-1 md:grid-cols-2 gap-4"></section>

  </div>

  <!-- Right-Side Slide-Over Ticker Factor Attribution Drawer -->
  <div id="drawer-backdrop" class="fixed inset-0 bg-black/60 backdrop-blur-[2px] hidden z-40"></div>
  <aside id="ticker-drawer" class="fixed top-0 right-0 h-full w-full max-w-xl bg-[#0c1322] border-l border-slate-700/80 shadow-2xl transform translate-x-full transition-transform duration-200 z-50 overflow-y-auto p-5 space-y-5">
    <div class="flex items-start justify-between gap-3 border-b border-slate-800 pb-3">
      <div>
        <div class="flex items-center gap-2">
          <h2 id="dr-ticker" class="text-xl font-bold font-mono-num text-slate-100">-</h2>
          <span id="dr-side-badge" class="text-xs font-bold px-2 py-0.5 rounded"></span>
          <span id="dr-sector" class="text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700"></span>
        </div>
        <p id="dr-horizon" class="text-xs font-mono-num text-slate-400 mt-1"></p>
      </div>
      <button id="btn-close-drawer" class="px-2.5 py-1 text-xs rounded-md bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700">ESC / Close</button>
    </div>
    <div id="dr-kpis" class="grid grid-cols-3 gap-2.5"></div>
    <div class="space-y-2">
      <h3 class="text-xs font-semibold uppercase tracking-wider text-sky-300">Why Recommended · 2-Week Signal Sleeve Drivers</h3>
      <div id="dr-sleeves" class="space-y-2 card-elev p-3"></div>
    </div>
    <div class="space-y-2">
      <h3 class="text-xs font-semibold uppercase tracking-wider text-amber-300">Stage-1 Fundamental &amp; Stage-2 RMT Factor Loadings (B<sub>i</sub>)</h3>
      <div id="dr-loadings" class="space-y-1.5 card-elev p-3 max-h-[260px] overflow-y-auto"></div>
    </div>
    <div class="space-y-2">
      <h3 class="text-xs font-semibold uppercase tracking-wider text-slate-400">Point-in-Time Underlying Metrics</h3>
      <div id="dr-fundamentals" class="grid grid-cols-2 sm:grid-cols-3 gap-2"></div>
    </div>
  </aside>

  <script>
    const STATIC_BUNDLE = __STATIC_PAYLOAD_JSON__;
    const IS_LIVE = STATIC_BUNDLE === null;

    const state = {
      models: [],
      modelId: "hrt_fundamental_ls_ext",
      asOfDate: "latest",
      availableDates: [],
      maxPositions: 20,
      maxAdds: 5,
      entryZThreshold: 0.85,
      capital: 100000,
      mode: "dynamic_beta_cash",
      maxPerSector: 4,
      minMdvM: 15,
      maxTailRiskPct: 100,
      sector: "ALL",
      search: "",
      sleeveWeightsOverride: null,
      factorTiltsOverride: {},
      studioBuiltModel: null,
      activeTab: "blotter",
      sortKey: "z_score",
      sortAsc: false,
      lastScreener: null,
      lastOverview: null,
      lastAudit: null,
      lastClusterEvo: null,
      evoColorMode: "rmt",
      evoPos: 4.0,
      evoPlaying: false,
      evoRafId: null,
      evoLastTs: 0,
      evoHitTargets: [],
    };

    const $ = (id) => document.getElementById(id);
    const fmtUSD = (v) => (v < 0 ? "-" : "") + "$" + Math.abs(v).toLocaleString("en-US", { maximumFractionDigits: 0 });
    const fmtSigned = (v, d = 2, suf = "") => (v === null || v === undefined || Number.isNaN(v)) ? "-" : `${v >= 0 ? "+" : ""}${Number(v).toFixed(d)}${suf}`;

    async function apiJson(url, opts) {
      const resp = await fetch(url, opts);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
      return await resp.json();
    }

    function setLiveBadge(mode, text) {
      const el = $("badge-live");
      $("badge-live-text").textContent = text;
      if (mode === "live") el.className = "inline-flex items-center gap-1.5 text-xs font-mono-num px-2.5 py-0.5 rounded-full bg-emerald-950/80 text-emerald-300 border border-emerald-700/60";
      else if (mode === "static") el.className = "inline-flex items-center gap-1.5 text-xs font-mono-num px-2.5 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-600";
      else el.className = "inline-flex items-center gap-1.5 text-xs font-mono-num px-2.5 py-0.5 rounded-full bg-amber-950/80 text-amber-300 border border-amber-700/60";
    }

    function connectSSE() {
      if (!IS_LIVE) {
        setLiveBadge("static", "OFFLINE SNAPSHOT");
        $("btn-refresh").classList.add("hidden");
        return;
      }
      const es = new EventSource("/api/events");
      es.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.event === "connected") setLiveBadge("live", `LIVE · LISTENING TO DATALAKE (v${msg.data_version})`);
          else if (msg.event === "data_updated") {
            setLiveBadge("live", `LIVE · SYNCED v${msg.data_version} (${new Date().toLocaleTimeString()})`);
            loadAll(true);
          }
        } catch (_) {}
      };
      es.onerror = () => setLiveBadge("warn", "RECONNECTING...");
    }

    async function initModels() {
      if (!IS_LIVE) {
        state.models = STATIC_BUNDLE.models || [];
        state.modelId = STATIC_BUNDLE.screener.meta.model_id;
      } else {
        const res = await apiJson("/api/models");
        state.models = res.models || [];
        if (state.models.length > 0 && !state.models.some((m) => m.model_id === state.modelId)) state.modelId = state.models[0].model_id;
      }
      const sel = $("sel-model");
      sel.innerHTML = "";
      for (const m of state.models) {
        const opt = document.createElement("option");
        opt.value = m.model_id;
        opt.textContent = `${m.model_id} (${m.last_date})`;
        if (m.model_id === state.modelId) opt.selected = true;
        sel.appendChild(opt);
      }
    }

    function buildStudioSliders(meta) {
      if (state.studioBuiltModel === meta.model_id) return;
      state.studioBuiltModel = meta.model_id;

      const sDiv = $("studio-sleeve-sliders");
      const labels = meta.sleeve_labels || {};
      const sw = (meta.snapshot && meta.snapshot.sleeve_weights) || {};
      sDiv.innerHTML = Object.entries(labels).map(([k, lbl]) => {
        const initPct = Math.round(((sw[k] !== undefined ? sw[k] : 0.25)) * 100);
        return `
          <div>
            <div class="flex justify-between text-xs mb-0.5">
              <span class="text-slate-200">${lbl}</span>
              <span id="sv-${k}" class="font-mono-num text-sky-300 font-semibold">${initPct}%</span>
            </div>
            <input type="range" min="0" max="100" step="5" value="${initPct}" data-sleeve-slider="${k}" class="w-full" />
          </div>
        `;
      }).join("");

      sDiv.querySelectorAll("input[data-sleeve-slider]").forEach((inp) => {
        inp.addEventListener("input", () => {
          const wMap = {};
          sDiv.querySelectorAll("input[data-sleeve-slider]").forEach((el) => {
            const k = el.dataset.sleeveSlider;
            const v = Number(el.value);
            $(`sv-${k}`).textContent = `${v}%`;
            wMap[k] = v / 100.0;
          });
          state.sleeveWeightsOverride = wMap;
        });
        inp.addEventListener("change", () => loadAll(true));
      });

      const fDiv = $("studio-factor-sliders");
      const mFactors = meta.manual_rotation_factors || [];
      fDiv.innerHTML = mFactors.map((mf) => `
        <div>
          <div class="flex justify-between text-xs mb-0.5">
            <span class="text-slate-200" title="${mf.hint}">${mf.label}</span>
            <span id="fv-${mf.key}" class="font-mono-num text-slate-400">0%</span>
          </div>
          <input type="range" min="-100" max="100" step="10" value="0" data-factor-slider="${mf.key}" class="w-full" />
        </div>
      `).join("");

      fDiv.querySelectorAll("input[data-factor-slider]").forEach((inp) => {
        inp.addEventListener("input", () => {
          const k = inp.dataset.factorSlider;
          const v = Number(inp.value);
          const lbl = $(`fv-${k}`);
          lbl.textContent = `${v > 0 ? "+" : ""}${v}%`;
          lbl.className = `font-mono-num font-semibold ${v < 0 ? "text-rose-400" : (v > 0 ? "text-emerald-400" : "text-slate-400")}`;
          state.factorTiltsOverride[k] = v / 100.0;
        });
        inp.addEventListener("change", () => loadAll(true));
      });
    }

    function renderGlossary(meta) {
      const g = meta.glossary || {};
      $("tab-glossary").innerHTML = Object.entries(g).map(([k, item]) => `
        <div class="card p-4 space-y-2">
          <div class="flex items-center justify-between gap-2">
            <h3 class="text-sm font-bold text-sky-300">${item.title}</h3>
            <span class="text-[11px] font-mono-num px-2 py-0.5 rounded bg-slate-800 text-slate-400">${k}</span>
          </div>
          <div class="text-xs font-mono-num text-amber-300/90 bg-slate-900/90 px-2.5 py-1.5 rounded border border-slate-800">${item.formula}</div>
          <p class="text-xs text-slate-300 leading-relaxed">${item.meaning}</p>
        </div>
      `).join("");
    }

    function populateDropdowns(meta) {
      state.availableDates = meta.available_dates || [];
      const selD = $("sel-date");
      if (selD.options.length !== state.availableDates.length || selD.dataset.model !== meta.model_id) {
        selD.innerHTML = "";
        selD.dataset.model = meta.model_id;
        for (let i = state.availableDates.length - 1; i >= 0; i--) {
          const d = state.availableDates[i];
          const opt = document.createElement("option");
          opt.value = d;
          opt.textContent = d;
          selD.appendChild(opt);
        }
      }
      selD.value = meta.as_of_date;

      const selS = $("sel-sector");
      const prevSec = state.sector;
      selS.innerHTML = '<option value="ALL">All Sectors</option>';
      for (const sec of meta.sectors || []) {
        const opt = document.createElement("option");
        opt.value = sec;
        opt.textContent = sec;
        if (sec === prevSec) opt.selected = true;
        selS.appendChild(opt);
      }
    }

    function driverPillsHtml(drivers) {
      if (!drivers || drivers.length === 0) return '<span class="text-slate-500">Neutral</span>';
      return drivers.map((d) => {
        const cls = d.z >= 0 ? "bg-emerald-950/70 text-emerald-300 border-emerald-700/50" : "bg-rose-950/70 text-rose-300 border-rose-700/50";
        return `<span class="inline-flex items-center px-1.5 py-0.5 rounded border text-[11px] font-mono-num ${cls}">${fmtSigned(d.z, 1)}&sigma; ${d.label}</span>`;
      }).join(" ");
    }

    function statusBadgeHtml(p) {
      if (p.status === "NEW_ADD") return `<span class="inline-block px-2 py-0.5 rounded text-[11px] font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-500/50">${p.status_label}</span>`;
      if (p.status === "HOLD_LOCKED") return `<span class="inline-block px-2 py-0.5 rounded text-[11px] font-semibold bg-sky-950 text-sky-300 border border-sky-700/50">${p.status_label}</span>`;
      return `<span class="inline-block px-2 py-0.5 rounded text-[11px] font-semibold bg-slate-800 text-emerald-300 border border-slate-600">${p.status_label}</span>`;
    }

    function renderAccruedExposures(summary) {
      // 1. Sectors
      const secEntries = Object.entries(summary.sector_alloc_pct || {});
      const secAlert = $("lbl-sec-alert");
      if (summary.sector_concentration_alert) {
        secAlert.textContent = `HIGH LEAN: ${summary.top_sector} (${summary.top_sector_pct}%)`;
        secAlert.className = "text-[11px] font-mono-num text-amber-300 font-bold";
      } else {
        secAlert.textContent = `Balanced (Top: ${summary.top_sector} ${summary.top_sector_pct}%)`;
        secAlert.className = "text-[11px] font-mono-num text-slate-400";
      }
      $("accrued-sectors").innerHTML = secEntries.map(([sec, pct]) => {
        const w = Math.min(100, pct * 2.0);
        const col = pct > 30 ? "bg-amber-400" : "bg-emerald-500/80";
        return `
          <div class="grid grid-cols-12 items-center gap-2 text-xs">
            <div class="col-span-4 truncate text-slate-200">${sec}</div>
            <div class="col-span-6 h-2 bg-slate-900 rounded overflow-hidden"><div class="${col} h-full rounded" style="width:${w}%"></div></div>
            <div class="col-span-2 text-right font-mono-num text-slate-300">${pct.toFixed(1)}%</div>
          </div>
        `;
      }).join("") || '<div class="text-xs text-slate-500">No sector exposure</div>';

      // 2. Style Factors
      const styles = (summary.style_exposures || []).slice(0, 8);
      const maxS = Math.max(0.8, ...styles.map((x) => Math.abs(x.exposure)));
      $("accrued-styles").innerHTML = styles.map((st) => {
        const pct = Math.min(100, Math.abs(st.exposure) / maxS * 100);
        const col = st.exposure >= 0 ? "bg-sky-400" : "bg-amber-400";
        return `
          <div class="grid grid-cols-12 items-center gap-2 text-xs">
            <div class="col-span-5 truncate text-slate-200">${st.label}</div>
            <div class="col-span-5 h-2 bg-slate-900 rounded overflow-hidden"><div class="${col} h-full rounded" style="width:${pct}%"></div></div>
            <div class="col-span-2 text-right font-mono-num ${st.exposure >= 0 ? "text-sky-300" : "text-amber-300"}">${fmtSigned(st.exposure, 2)}</div>
          </div>
        `;
      }).join("") || '<div class="text-xs text-slate-500">No style loadings</div>';

      // 3. RMT Latent Themes (Cross-Sectionally Standardized ±σ) with Dominant Sector & Book Anchor Tickers
      const themes = (summary.rmt_themes || []).slice(0, 5);
      const maxT = Math.max(0.5, ...themes.map((x) => Math.abs(x.exposure)));
      $("accrued-themes").innerHTML = themes.map((th) => {
        const pct = Math.min(100, (Math.abs(th.exposure) / maxT) * 100);
        const barCol = th.exposure >= 0 ? "bg-purple-400" : "bg-rose-400";
        return `
          <div class="card-elev px-2.5 py-1.5 text-xs space-y-1">
            <div class="flex justify-between items-center font-mono-num gap-2">
              <span class="text-purple-300 font-semibold truncate">${th.factor} <span class="text-[10px] font-normal text-slate-400">(${th.theme_label || "Latent"})</span></span>
              <span class="${th.exposure >= 0 ? "text-emerald-300" : "text-rose-300"} font-bold shrink-0">${fmtSigned(th.exposure, 2)}&sigma;</span>
            </div>
            <div class="w-full h-1.5 bg-slate-900 rounded overflow-hidden"><div class="${barCol} h-full rounded" style="width:${pct}%"></div></div>
            <div class="text-[11px] text-slate-400 font-mono-num truncate">Anchors: ${(th.top_anchors || []).join(", ")}</div>
          </div>
        `;
      }).join("") || '<div class="text-xs text-slate-500">No latent RMT themes</div>';
    }

    function renderScreener(data) {
      state.lastScreener = data;
      const { meta, blotter, universe_screener } = data;
      populateDropdowns(meta);
      buildStudioSliders(meta);
      renderGlossary(meta);

      $("lbl-asof").textContent = meta.as_of_date;
      $("lbl-exec").textContent = meta.entry_timestamp_et;
      $("lbl-exit").textContent = meta.exit_timestamp_et;
      $("lbl-ver").textContent = `v${meta.data_version}`;

      const s = blotter.summary;
      const sn = meta.snapshot;
      $("kpi-pos").textContent = `${s.n_positions} / ${blotter.max_positions} Longs`;
      $("kpi-pos-sub").textContent = `${s.n_locked} locked (<10 cal d) · ${s.n_eligible_held} held >=10d`;

      $("kpi-actions").textContent = `${fmtUSD(s.today_new_deploy_usd || 0)} / ${fmtUSD(s.max_deploy_usd || 0)}`;
      $("kpi-actions-sub").textContent = `+${s.n_new_adds} Adds / -${s.n_exits} Exits · Cap ${s.max_deploy_pct}% (${blotter.max_adds}/${blotter.max_positions})`;

      $("kpi-invested").textContent = `${fmtUSD(s.total_market_value_usd || 0)} / ${fmtUSD(s.cash_reserve_usd || 0)}`;
      $("kpi-invested-sub").textContent = `Cost ${fmtUSD(s.total_entry_cost_usd || 0)} · Unreal ${fmtUSD(s.total_unrealized_pnl_usd || 0)}`;

      $("kpi-beta").textContent = `β ${s.net_beta.toFixed(2)} · ${s.top_sector.slice(0, 8)}`;
      $("kpi-beta-sub").textContent = `Top Sector ${s.top_sector_pct}% · β Tgt ${sn.beta_target ?? "-"}`;

      $("kpi-alpha").textContent = `${fmtSigned(s.est_2w_alpha_bps, 0)} bps`;
      $("kpi-vol-sub").textContent = `Est 2W Vol: ±${s.est_2w_vol_pct.toFixed(2)}%`;

      $("kpi-health").textContent = `Cos ${sn.subspace_mean_cosine ?? "-"}`;
      $("kpi-health-sub").textContent = `${sn.n_factors_fund} Fund + ${sn.n_factors_rmt} RMT`;

      renderAccruedExposures(s);

      // Exits Today Banner
      const exits = blotter.exits_today || [];
      $("exits-card").classList.toggle("hidden", exits.length === 0);
      $("lbl-exits-count").textContent = `${exits.length} exit(s)`;
      $("tbl-exits").innerHTML = exits.map((ex) => `
        <tr class="row-click" data-ticker="${ex.ticker}">
          <td class="py-2 px-3"><span class="px-2 py-0.5 rounded text-[11px] font-mono-num font-bold bg-rose-500/20 text-rose-300 border border-rose-500/50">${ex.order_action || ("SELL " + (ex.shares_held || 0) + " sh")}</span></td>
          <td class="py-2 px-3 font-mono-num font-bold text-amber-200">${ex.ticker} <span class="text-[11px] font-normal text-slate-400">${ex.sector}</span></td>
          <td class="py-2 px-2 font-mono-num text-slate-400">${ex.entry_date}</td>
          <td class="py-2 px-2 text-right font-mono-num text-slate-300">${ex.holding_days}d</td>
          <td class="py-2 px-2 text-right font-mono-num text-slate-300">${fmtUSD(ex.entry_cost_usd || 0)} &rarr; ${fmtUSD(ex.exit_value_usd || 0)}</td>
          <td class="py-2 px-2 text-right font-mono-num font-semibold ${ex.realized_since_entry_pct >= 0 ? "text-emerald-400" : "text-rose-400"}">${fmtUSD(ex.realized_pnl_usd || 0)} (${fmtSigned(ex.realized_since_entry_pct, 2, "%")})</td>
          <td class="py-2 px-2 text-right font-mono-num text-slate-300">${fmtSigned(ex.z_score, 2)}&sigma;</td>
          <td class="py-2 px-3 text-amber-300/90">${ex.reason}</td>
        </tr>
      `).join("");

      // Active Long-Only Rolling Book Table (Frozen Shares · Zero Intra-Hold Rebalancing)
      const positions = blotter.positions || [];
      $("lbl-book-summary").textContent = `${positions.length} active · Slot Budget ${fmtUSD(s.slot_budget_usd || 0)} · Today Deploy ${fmtUSD(s.today_new_deploy_usd || 0)} / Max ${fmtUSD(s.max_deploy_usd || 0)} (${s.max_deploy_pct}%) · Zero Intra-Hold Rebal`;
      const tbP = $("tbl-positions");
      tbP.innerHTML = positions.map((it) => {
        const ordCls = it.status === "NEW_ADD"
          ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/50"
          : "bg-slate-800/90 text-sky-300 border border-slate-700";
        return `
        <tr class="row-click ${it.status === "NEW_ADD" ? "bg-emerald-950/20" : ""}" data-ticker="${it.ticker}">
          <td class="py-2.5 px-3">${statusBadgeHtml(it)}</td>
          <td class="py-2.5 px-3">
            <div class="font-bold font-mono-num text-slate-100 text-[13px]">${it.ticker}</div>
            <div class="text-[11px] text-slate-400">${it.sector} · Ref $${it.raw_close.toFixed(2)} · Gap &plusmn;${it.max_gap_guard_pct.toFixed(1)}%</div>
          </td>
          <td class="py-2.5 px-2 text-right font-mono-num">
            <div><span class="inline-block px-2 py-0.5 rounded font-bold text-[11px] ${ordCls}">${it.order_action || ("HOLD " + it.est_shares + " sh")}</span></div>
            <div class="text-[10px] text-slate-500 mt-0.5">${it.status === "NEW_ADD" ? "Entry 09:40 ET" : "Frozen · No Rebal"}</div>
          </td>
          <td class="py-2.5 px-2 text-right font-mono-num">
            <div class="text-slate-200 font-semibold">${fmtUSD(it.entry_cost_usd || it.notional)} &rarr; ${fmtUSD(it.current_value_usd || it.notional)}</div>
            <div class="text-[11px] text-slate-400">Entry $${(it.entry_px || it.raw_close).toFixed(2)} · ${it.weight_pct.toFixed(1)}% NAV</div>
          </td>
          <td class="py-2.5 px-2 text-right font-mono-num">
            <div class="text-slate-300">${it.entry_date}</div>
            <div class="text-[11px] font-semibold ${it.realized_since_entry_pct >= 0 ? "text-emerald-400" : "text-rose-400"}">${it.status === "NEW_ADD" ? "Pending Fill" : (fmtUSD(it.unrealized_pnl_usd || 0) + " (" + fmtSigned(it.realized_since_entry_pct, 2, "%") + ")")}</div>
          </td>
          <td class="py-2.5 px-2 text-right font-mono-num">
            <div class="text-sky-300 font-semibold">${fmtSigned(it.z_score, 2)}&sigma;</div>
            <div class="text-[11px] text-emerald-300">${fmtSigned(it.alpha_2w_bps, 0)} bps</div>
          </td>
          <td class="py-2.5 px-2 text-right font-mono-num">
            <div><span class="text-emerald-400">+${it.upside_p90_2w_pct.toFixed(1)}%</span> / <span class="text-rose-400">-${it.downside_cvar95_2w_pct.toFixed(1)}%</span></div>
            <div class="text-[11px] text-slate-400">R/R ${it.asymmetry_ratio.toFixed(2)}x · &beta; ${it.market_beta.toFixed(2)}</div>
          </td>
          <td class="py-2.5 px-3"><div class="flex flex-wrap gap-1">${driverPillsHtml(it.drivers)}</div></td>
        </tr>
      `;
      }).join("") || `<tr><td colspan="8" class="py-8 text-center text-slate-500">No long positions qualify under current filters.</td></tr>`;

      tbP.querySelectorAll("tr[data-ticker]").forEach((tr) => tr.addEventListener("click", () => openTickerDrawer(tr.dataset.ticker)));
      $("tbl-exits").querySelectorAll("tr[data-ticker]").forEach((tr) => tr.addEventListener("click", () => openTickerDrawer(tr.dataset.ticker)));

      renderScreenerTable(universe_screener || []);
    }

    function renderScreenerTable(rows) {
      const sorted = [...rows].sort((a, b) => {
        const va = a[state.sortKey], vb = b[state.sortKey];
        if (typeof va === "string") return state.sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
        return state.sortAsc ? (va - vb) : (vb - va);
      });
      $("lbl-screener-count").textContent = `${sorted.length} long candidates shown`;
      const tb = $("tbl-screener");
      tb.innerHTML = sorted.map((it) => {
        const badge = it.in_blotter ? `<span class="px-1.5 py-0.5 rounded text-[10px] font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 mr-1">IN BOOK</span>` : "";
        return `
          <tr class="row-click ${it.in_blotter ? "bg-emerald-950/15" : ""}" data-ticker="${it.ticker}">
            <td class="py-2 px-3 font-mono-num font-bold text-slate-100">${badge}${it.ticker}</td>
            <td class="py-2 px-2 text-slate-300">${it.sector}</td>
            <td class="py-2 px-2 text-right font-mono-num font-semibold text-emerald-400">${fmtSigned(it.z_score, 2)}</td>
            <td class="py-2 px-2 text-right font-mono-num text-emerald-300">${fmtSigned(it.alpha_2w_bps, 0)}</td>
            <td class="py-2 px-2 text-right font-mono-num text-emerald-400">+${it.upside_p90_2w_pct.toFixed(1)}%</td>
            <td class="py-2 px-2 text-right font-mono-num text-rose-400">-${it.downside_cvar95_2w_pct.toFixed(1)}%</td>
            <td class="py-2 px-2 text-right font-mono-num ${it.asymmetry_ratio >= 0.8 ? "text-sky-300" : "text-amber-300"}">${it.asymmetry_ratio.toFixed(2)}x</td>
            <td class="py-2 px-2 text-right font-mono-num text-slate-300">${it.market_beta.toFixed(2)}</td>
            <td class="py-2 px-2 text-right font-mono-num text-slate-300">$${it.raw_close.toFixed(2)}</td>
            <td class="py-2 px-2 text-right font-mono-num text-slate-400">$${it.mdv_m.toFixed(0)}M</td>
            <td class="py-2 px-3"><div class="flex flex-wrap gap-1">${driverPillsHtml(it.drivers)}</div></td>
          </tr>
        `;
      }).join("");
      tb.querySelectorAll("tr[data-ticker]").forEach((tr) => tr.addEventListener("click", () => openTickerDrawer(tr.dataset.ticker)));
    }

    async function openTickerDrawer(ticker) {
      let detail = null;
      if (!IS_LIVE) { detail = (STATIC_BUNDLE.ticker_details || {})[ticker]; if (!detail) return; }
      else detail = await apiJson(`/api/ticker/${encodeURIComponent(ticker)}?model_id=${encodeURIComponent(state.modelId)}&as_of_date=${encodeURIComponent(state.lastScreener.meta.as_of_date)}`);

      $("dr-ticker").textContent = detail.ticker;
      $("dr-sector").textContent = detail.sector;
      $("dr-side-badge").textContent = "LONG-ONLY CANDIDATE";
      $("dr-side-badge").className = "text-xs font-bold px-2 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-700/60";
      $("dr-horizon").textContent = `Signal ${detail.as_of_date} 16:00 ET → Entry ${detail.entry_timestamp_et} → 2W Eligible ${detail.exit_timestamp_et}`;

      $("dr-kpis").innerHTML = [
        ["2W Expected Alpha", `${fmtSigned(detail.alpha_2w_bps, 0)} bps`, "text-emerald-400"],
        ["2W Idio / Total Vol", `±${detail.idio_vol_2w_pct}% / ±${detail.total_vol_2w_pct}%`, "text-amber-300"],
        ["09:40 Gap Guard / Px", `±${detail.max_gap_guard_pct || "-"}% · $${detail.raw_close}`, "text-sky-300"],
        ["Market Beta / MDV", `β ${detail.market_beta} · $${detail.mdv_m}M/d`, "text-slate-200"],
        ["Market Cap", detail.market_cap_b ? `$${detail.market_cap_b}B` : "-", "text-slate-200"],
        ["Composite Z-Score", fmtSigned(detail.z_composite, 2, "σ"), "text-emerald-300"],
      ].map(([lbl, val, col]) => `<div class="card-elev p-2.5"><div class="text-[11px] text-slate-400">${lbl}</div><div class="text-sm font-mono-num font-bold mt-0.5 ${col}">${val}</div></div>`).join("");

      $("dr-sleeves").innerHTML = (detail.sleeves || []).map((sl) => {
        const pct = Math.min(100, Math.abs(sl.z_score) / 3.0 * 100);
        const barCol = sl.z_score >= 0 ? "bg-emerald-500" : "bg-rose-500";
        return `<div><div class="flex justify-between text-xs mb-1"><span class="text-slate-200 font-medium">${sl.label}</span><span class="font-mono-num font-semibold ${sl.z_score >= 0 ? "text-emerald-400" : "text-rose-400"}">${fmtSigned(sl.z_score, 2)}σ</span></div><div class="w-full h-2 bg-slate-900 rounded overflow-hidden"><div class="${barCol} h-full rounded" style="width:${pct}%"></div></div></div>`;
      }).join("");

      const maxL = Math.max(1.5, ...(detail.factor_loadings || []).map((f) => Math.abs(f.loading)));
      $("dr-loadings").innerHTML = (detail.factor_loadings || []).map((f) => {
        const pct = Math.min(100, Math.abs(f.loading) / maxL * 100);
        const tagCol = f.kind === "RMT" ? "text-purple-300" : (f.kind === "SECTOR" ? "text-amber-300" : "text-sky-300");
        const barCol = f.loading >= 0 ? "bg-sky-500/80" : "bg-amber-500/80";
        return `<div class="grid grid-cols-12 items-center gap-2 text-xs"><div class="col-span-5 font-mono-num truncate ${tagCol}">${f.factor}</div><div class="col-span-5 h-2 bg-slate-900 rounded overflow-hidden"><div class="${barCol} h-full rounded" style="width:${pct}%"></div></div><div class="col-span-2 text-right font-mono-num text-slate-300">${fmtSigned(f.loading, 2)}</div></div>`;
      }).join("");

      const fMap = detail.fundamentals || {};
      $("dr-fundamentals").innerHTML = Object.entries(fMap).map(([k, v]) => `<div class="card-elev p-2"><div class="text-[11px] text-slate-400">${k.replace(/_/g, " ")}</div><div class="text-xs font-mono-num font-semibold text-slate-200 mt-0.5">${v === null || v === undefined ? "-" : v}</div></div>`).join("");

      $("drawer-backdrop").classList.remove("hidden");
      $("ticker-drawer").classList.remove("translate-x-full");
    }

    function closeDrawer() {
      $("drawer-backdrop").classList.add("hidden");
      $("ticker-drawer").classList.add("translate-x-full");
    }

    function drawMultiLineChart(canvasId, dates, seriesMap, colors, yFmt) {
      const cv = $(canvasId);
      if (!cv || !dates || dates.length < 2) return;
      const dpr = window.devicePixelRatio || 1;
      const w = cv.clientWidth || 540, h = cv.clientHeight || 250;
      cv.width = w * dpr; cv.height = h * dpr;
      const ctx = cv.getContext("2d");
      ctx.scale(dpr, dpr); ctx.clearRect(0, 0, w, h);

      const pad = { l: 52, r: 16, t: 28, b: 28 }, plotW = w - pad.l - pad.r, plotH = h - pad.t - pad.b;
      const entries = Object.entries(seriesMap).filter(([, arr]) => arr && arr.length === dates.length);
      if (entries.length === 0) return;

      let yMin = Infinity, yMax = -Infinity;
      for (const [, arr] of entries) for (const v of arr) if (v !== null && v !== undefined && Number.isFinite(v)) { if (v < yMin) yMin = v; if (v > yMax) yMax = v; }
      if (!Number.isFinite(yMin)) return;
      const span = Math.max(1e-6, yMax - yMin); yMin -= span * 0.06; yMax += span * 0.06;
      const xPos = (i) => pad.l + (i / (dates.length - 1)) * plotW;
      const yPos = (v) => pad.t + (1 - (v - yMin) / (yMax - yMin)) * plotH;

      ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1; ctx.fillStyle = "#94a3b8"; ctx.font = "11px ui-monospace, monospace";
      for (let g = 0; g <= 4; g++) {
        const val = yMin + (g / 4) * (yMax - yMin), yy = yPos(val);
        ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(w - pad.r, yy); ctx.stroke();
        ctx.fillText(yFmt(val), 4, yy + 3);
      }
      for (const xi of [0, Math.floor(dates.length * 0.33), Math.floor(dates.length * 0.66), dates.length - 1]) {
        ctx.fillText(dates[xi].slice(0, 10), Math.min(w - 65, Math.max(pad.l, xPos(xi) - 24)), h - 8);
      }
      let lx = pad.l;
      entries.forEach(([name, arr], idx) => {
        const col = colors[idx % colors.length];
        ctx.strokeStyle = col; ctx.lineWidth = idx === 0 ? 2.1 : 1.5;
        ctx.beginPath(); let st = false;
        for (let i = 0; i < arr.length; i++) {
          const v = arr[i]; if (v === null || v === undefined || !Number.isFinite(v)) continue;
          if (!st) { ctx.moveTo(xPos(i), yPos(v)); st = true; } else ctx.lineTo(xPos(i), yPos(v));
        }
        ctx.stroke();
        ctx.fillStyle = col; ctx.fillRect(lx, 8, 10, 3);
        ctx.fillStyle = "#cbd5e1"; ctx.fillText(name, lx + 14, 13);
        lx += Math.min(155, ctx.measureText(name).width + 26);
      });
    }

    function drawSpectrumBars(canvasId, specRows) {
      const cv = $(canvasId);
      if (!cv || !specRows || specRows.length === 0) return;
      const dpr = window.devicePixelRatio || 1;
      const w = cv.clientWidth || 540, h = cv.clientHeight || 250;
      cv.width = w * dpr; cv.height = h * dpr;
      const ctx = cv.getContext("2d"); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, w, h);
      const pad = { l: 46, r: 16, t: 24, b: 28 }, plotW = w - pad.l - pad.r, plotH = h - pad.t - pad.b;
      const rows = specRows.slice(0, 30), maxEv = Math.max(5, ...rows.map((r) => r.ev || 0)), mp = rows[0].mp || 0;
      $("obs-spec-kpi").textContent = `MP Edge λ+ = ${mp.toFixed(2)} · Top-1 λ1 = ${(rows[0].ev || 0).toFixed(1)}`;
      const bw = Math.max(4, plotW / rows.length - 3);
      rows.forEach((r, i) => {
        const x = pad.l + i * (plotW / rows.length), bh = ((r.ev || 0) / maxEv) * plotH;
        ctx.fillStyle = r.cls === "rmt_signal" ? "#38bdf8" : (r.cls === "rmt_glitch" ? "#f59e0b" : "#334155");
        ctx.fillRect(x, pad.t + plotH - bh, bw, bh);
      });
      const mpY = pad.t + plotH - (mp / maxEv) * plotH;
      ctx.strokeStyle = "#f43f5e"; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(pad.l, mpY); ctx.lineTo(w - pad.r, mpY); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = "#f43f5e"; ctx.font = "11px ui-monospace, monospace";
      ctx.fillText(`MP Threshold (${mp.toFixed(2)})`, w - 155, Math.max(pad.t + 12, mpY - 5));
    }

    function renderOverview(ov) {
      state.lastOverview = ov;
      const oos = ov.oos || {}, k = oos.kpis || {};
      $("obs-oos-kpi").textContent = k.n_oos_days ? `Excess SR ${k.excess_sharpe} · NW t=${k.nw_tstat} · ${k.n_oos_days}d` : "";
      if (oos.dates && oos.dates.length > 2) {
        const fmtY = oos.curve_unit === "wealth" ? (v) => `$${v.toFixed(2)}` : (v) => `${v.toFixed(1)}%`;
        drawMultiLineChart("cv-oos", oos.dates, oos.curves || {}, ["#38bdf8", "#e2e8f0", "#10b981", "#f59e0b"], fmtY);
        drawMultiLineChart("cv-sleeves", oos.dates, oos.sleeve_curves || {}, ["#10b981", "#38bdf8", "#f59e0b", "#f43f5e"], (v) => `${v.toFixed(1)}%`);
      }
      const st = ov.stability || {};
      if (st.dates && st.dates.length > 2) {
        const sMap = { "Subspace Cos": st.subspace_cos, "Fund Cos": st.fund_cos, "RMT Cos": st.rmt_cos };
        if (st.beta_target && st.beta_target.length === st.dates.length) sMap["Dynamic Beta"] = st.beta_target;
        drawMultiLineChart("cv-stability", st.dates, sMap, ["#38bdf8", "#10b981", "#a855f7", "#f59e0b"], (v) => v.toFixed(2));
      }
      drawSpectrumBars("cv-spectrum", ov.spectrum || []);
    }

    function renderObservatoryAudit(audit) {
      state.lastAudit = audit;
      if (!audit) return;

      const reg = audit.regime_rotation || {};
      if (reg.available && reg.current_regime) {
        const cr = reg.current_regime;
        const badge = $("badge-regime");
        badge.textContent = `REGIME: ${cr.display}`;
        badge.className = cr.label === "high_rotation"
          ? "inline-flex items-center text-xs font-mono-num px-2.5 py-0.5 rounded-full bg-rose-950/80 text-rose-300 border border-rose-700/60"
          : (cr.label === "stable"
            ? "inline-flex items-center text-xs font-mono-num px-2.5 py-0.5 rounded-full bg-emerald-950/80 text-emerald-300 border border-emerald-700/60"
            : "inline-flex items-center text-xs font-mono-num px-2.5 py-0.5 rounded-full bg-amber-950/80 text-amber-300 border border-amber-700/60");

        const rc = reg.regime_day_counts || {};
        $("reg-subtitle").textContent = `Stable (${rc.stable_days || 0}d) vs. Moderate (${rc.moderate_days || 0}d) vs. High Rotation / Regime Shift (${rc.high_rotation_days || 0}d)`;
        $("reg-current-pill").innerHTML = `<span class="px-2 py-1 rounded bg-slate-900 border border-slate-700 text-slate-300">Subspace MinCos <strong class="text-sky-300">${cr.subspace_min_cosine ?? "-"}</strong> · RMT Cos <strong class="text-purple-300">${cr.mean_rmt_matched_cosine ?? "-"}</strong> · Top-1 <strong class="text-amber-300">${cr.top1_var_share ?? "-"}</strong></span>`;

        $("tbl-regime").innerHTML = (reg.scorecard || []).map((row) => {
          const fmtC = (st) => `<span class="${st.sharpe >= 0 ? "text-emerald-300" : "text-rose-300"}">${fmtSigned(st.ann_ret_pct, 1, "%")}</span> <span class="text-slate-400">(${fmtSigned(st.sharpe, 2)})</span>`;
          const delCls = row.rotation_resilience_delta >= 0 ? "text-emerald-400 font-bold" : "text-rose-400";
          return `<tr><td class="py-2 px-3 font-semibold text-slate-100">${row.name}</td><td class="py-2 px-2"><span class="px-1.5 py-0.5 rounded text-[10px] bg-slate-800 text-slate-300">${row.kind}</span></td><td class="py-2 px-2 text-right font-mono-num">${fmtC(row.stable)}</td><td class="py-2 px-2 text-right font-mono-num">${fmtC(row.moderate)}</td><td class="py-2 px-2 text-right font-mono-num font-semibold">${fmtC(row.high_rotation)}</td><td class="py-2 px-3 text-right font-mono-num ${delCls}">${fmtSigned(row.rotation_resilience_delta, 2)}</td></tr>`;
        }).join("");
      }

      const v = audit.vintage_2w || {};
      if (!v.available) {
        $("vint-subtitle").textContent = v.reason || "Unavailable";
        $("vint-kpis").innerHTML = "";
        $("tbl-vintage").innerHTML = `<tr><td colspan="7" class="py-6 text-center text-slate-500">${v.reason || "Unavailable"}</td></tr>`;
        return;
      }
      const vs = v.summary;
      $("vint-subtitle").textContent = `Vintage Signal ${v.vintage_signal_date} → Entry ${v.vintage_entry_date} (09:40 ET proxy) → Eval ${v.eval_date} (${v.days_elapsed} trading days)`;
      $("vint-kpis").innerHTML = [
        ["Realized 2W", `${fmtSigned(vs.total_ret_pct, 2, "%")} (${fmtUSD(vs.total_pnl_usd)})`, vs.total_ret_pct >= 0 ? "text-emerald-300 border-emerald-700/60 bg-emerald-950/50" : "text-rose-300 border-rose-700/60 bg-rose-950/50"],
        ["Hit Rate", `${vs.hit_rate_pct}% (${vs.n_positions} longs)`, "text-sky-300 border-slate-700 bg-slate-900"],
        ["Best / Worst", `${vs.best_ticker} (${fmtSigned(vs.best_pnl_bps, 0)}bps) / ${vs.worst_ticker} (${fmtSigned(vs.worst_pnl_bps, 0)}bps)`, "text-slate-300 border-slate-700 bg-slate-900"],
      ].map(([k, val, cls]) => `<span class="px-2.5 py-1 rounded border ${cls}">${k}: <strong>${val}</strong></span>`).join("");

      if (v.path && v.path.dates && v.path.dates.length >= 2) {
        drawMultiLineChart("cv-vintage", v.path.dates, { "Long-Only Book (%)": v.path.portfolio_pct }, ["#10b981"], (x) => `${x.toFixed(1)}%`);
      }

      const tbV = $("tbl-vintage");
      tbV.innerHTML = (v.positions || []).map((p) => {
        const rCls = p.realized_ret_pct >= 0 ? "text-emerald-400" : "text-rose-400";
        const hitChip = p.hit ? '<span class="px-1.5 py-0.5 rounded text-[10px] bg-emerald-950 text-emerald-300 border border-emerald-700/50">HIT</span>' : '<span class="px-1.5 py-0.5 rounded text-[10px] bg-rose-950 text-rose-300 border border-rose-700/50">MISS</span>';
        return `<tr class="row-click" data-ticker="${p.ticker}"><td class="py-1.5 px-2 font-mono-num font-bold text-slate-100">${p.ticker} <span class="text-[10px] font-normal text-slate-500">${p.sector.slice(0, 6)}</span></td><td class="py-1.5 px-2 text-right font-mono-num text-slate-300">${p.weight_pct.toFixed(1)}%</td><td class="py-1.5 px-2 text-right font-mono-num text-slate-400">$${p.entry_px.toFixed(1)} &rarr; $${p.current_px.toFixed(1)}</td><td class="py-1.5 px-2 text-right font-mono-num font-semibold ${rCls}">${fmtSigned(p.realized_ret_pct, 2, "%")}</td><td class="py-1.5 px-2 text-right font-mono-num ${p.pnl_bps >= 0 ? "text-emerald-300" : "text-rose-300"}">${fmtSigned(p.pnl_bps, 0)} / ${fmtUSD(p.pnl_usd)}</td><td class="py-1.5 px-2 text-right font-mono-num text-amber-300">${p.mae_pct.toFixed(1)}%</td><td class="py-1.5 px-2 text-center">${hitChip}</td></tr>`;
      }).join("");
      tbV.querySelectorAll("tr[data-ticker]").forEach((tr) => tr.addEventListener("click", () => openTickerDrawer(tr.dataset.ticker)));
    }

    const CLUSTER_PALETTE = ["#38bdf8", "#10b981", "#f59e0b", "#a855f7", "#f43f5e", "#14b8a6", "#fb923c", "#e879f9"];
    const clusterColor = (cid) => (cid === null || cid === undefined || cid < 0) ? "#475569" : CLUSTER_PALETTE[Math.abs(cid) % CLUSTER_PALETTE.length];

    function renderClusterEvolution(evo) {
      state.lastClusterEvo = evo;
      if (!evo || !evo.available || !evo.weeks || evo.weeks.length < 2) {
        $("evo-subtitle").textContent = (evo && evo.reason) || "Cluster evolution unavailable";
        $("evo-metrics").innerHTML = "";
        return;
      }
      const nW = evo.weeks.length;
      const inp = $("inp-evo-week");
      inp.max = String(nW - 1);
      if (state.evoPos > nW - 1) state.evoPos = nW - 1;
      inp.value = String(state.evoPos);

      $("evo-subtitle").textContent = `${evo.n_tickers} liquid equities (${evo.n_held_in_map} from your active book) · ${evo.weeks[0].date} → ${evo.weeks[nW - 1].date}`;
      $("evo-week-pills").innerHTML = evo.weeks.map((wk, idx) => `
        <button data-evo-idx="${idx}" class="px-1.5 py-0.5 rounded border ${Math.round(state.evoPos) === idx ? "bg-sky-500/25 border-sky-400 text-sky-200 font-bold" : "bg-slate-900 border-slate-700 text-slate-400 hover:text-slate-200"}">${wk.label}</button>
      `).join("");
      $("evo-week-pills").querySelectorAll("button[data-evo-idx]").forEach((btn) => {
        btn.addEventListener("click", () => {
          stopEvoPlay();
          state.evoPos = Number(btn.dataset.evoIdx);
          $("inp-evo-week").value = String(state.evoPos);
          drawClusterEvoFrame();
        });
      });
      drawClusterEvoFrame();
    }

    function convexHull2D(pts) {
      if (pts.length < 3) return pts;
      const s = [...pts].sort((a, b) => a.x === b.x ? a.y - b.y : a.x - b.x);
      const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
      const lo = [];
      for (const p of s) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
      const hi = [];
      for (let i = s.length - 1; i >= 0; i--) { const p = s[i]; while (hi.length >= 2 && cross(hi[hi.length - 2], hi[hi.length - 1], p) <= 0) hi.pop(); hi.push(p); }
      hi.pop(); lo.pop();
      return lo.concat(hi);
    }

    function drawClusterEvoFrame() {
      const evo = state.lastClusterEvo;
      if (!evo || !evo.available || !evo.weeks || evo.weeks.length < 2) return;
      const cv = $("cv-cluster-evo");
      if (!cv) return;
      const nW = evo.weeks.length;
      const pos = Math.max(0, Math.min(nW - 1, state.evoPos));
      const i0 = Math.floor(pos);
      const i1 = Math.min(nW - 1, i0 + 1);
      const frac = pos - i0;
      const w0 = evo.weeks[i0];
      const w1 = evo.weeks[i1];
      const wDisp = evo.weeks[Math.round(pos)];
      const isRmt = state.evoColorMode === "rmt";
      const xKey = isRmt ? "x_rmt" : "x_ret";
      const yKey = isRmt ? "y_rmt" : "y_ret";

      $("evo-frame-label").textContent = `${wDisp.label} (${wDisp.date})`;
      $("evo-legend-mode").textContent = isRmt ? "RMT Residual Space" : "63d Return Space";
      $("evo-legend-mode").className = `text-[10px] font-mono-num ${isRmt ? "text-purple-300" : "text-sky-300"}`;

      $("evo-week-pills").querySelectorAll("button[data-evo-idx]").forEach((btn) => {
        const active = Number(btn.dataset.evoIdx) === Math.round(pos);
        btn.className = active
          ? "px-1.5 py-0.5 rounded border bg-sky-500/25 border-sky-400 text-sky-200 font-bold"
          : "px-1.5 py-0.5 rounded border bg-slate-900 border-slate-700 text-slate-400 hover:text-slate-200";
      });

      // Render named Color Legend & Active Book Crowding
      const groups = (isRmt ? wDisp.rmt_groups : wDisp.ret_groups) || [];
      $("evo-group-legend").innerHTML = groups.map((g) => {
        const col = clusterColor(g.id);
        const bookTag = g.held_count > 0
          ? `<span class="text-emerald-300 font-bold">${g.held_count} in book</span> <span class="text-slate-400">(${(g.held_tickers || []).slice(0, 4).join(", ")}${g.held_count > 4 ? "…" : ""})</span>`
          : `<span class="text-slate-500">0 in book</span>`;
        return `
          <div class="flex items-start gap-2 text-[11px]">
            <span class="w-2.5 h-2.5 rounded-full mt-0.5 shrink-0" style="background:${col}"></span>
            <div class="min-w-0 flex-1">
              <div class="flex justify-between gap-1 font-mono-num">
                <span class="text-slate-200 font-semibold truncate">${g.label}</span>
                <span class="text-slate-400 shrink-0">${g.count} stk</span>
              </div>
              <div class="text-[10px] font-mono-num truncate">${bookTag}</div>
            </div>
          </div>
        `;
      }).join("") || '<div class="text-xs text-slate-500">No groups detected</div>';

      // Render explicit Week-over-Week Cluster Migrations (explains why any node changed color!)
      const migs = (isRmt ? wDisp.rmt_migrations : wDisp.ret_migrations) || [];
      if (Math.round(pos) === 0) {
        $("evo-migrations").innerHTML = '<div class="text-slate-500">Baseline week (W-4) · Scrub forward to see cluster migrations.</div>';
      } else if (migs.length === 0) {
        $("evo-migrations").innerHTML = '<div class="text-emerald-400">Zero cluster migrations this week (stable memberships).</div>';
      } else {
        $("evo-migrations").innerHTML = migs.slice(0, 6).map((mg) => `
          <div class="flex items-center justify-between gap-1 ${mg.held ? "text-amber-200 font-semibold" : "text-slate-400"}">
            <span>${mg.ticker}${mg.held ? " ★" : ""}</span>
            <span class="truncate text-right">${mg.from_id === -1 ? "Idio" : (isRmt ? "R" : "C") + mg.from_id} &rarr; ${mg.to_id === -1 ? "Idio" : (isRmt ? "R" : "C") + mg.to_id}</span>
          </div>
        `).join("");
      }

      const m = wDisp.metrics || {};
      $("evo-metrics").innerHTML = [
        ["RMT vs Return ARI", m.ari_rmt_vs_ret ?? "-", "text-purple-300"],
        ["1W Group Stability", isRmt ? (m.rmt_stability_ari ?? "-") : (m.ret_stability_ari ?? "-"), ((isRmt ? m.rmt_stability_ari : m.ret_stability_ari) ?? 1) < 0.45 ? "text-amber-300" : "text-emerald-300"],
        ["Active Groups", isRmt ? `${m.rmt_n_clusters} RMT (Sil ${m.rmt_silhouette ?? "-"})` : `${m.ret_n_clusters} Ret (Sil ${m.ret_silhouette ?? "-"})`, isRmt ? "text-purple-200" : "text-sky-200"],
        ["Unclustered (Idio)", isRmt ? `${m.rmt_noise_pct}%` : `${m.ret_noise_pct}%`, "text-slate-300"],
      ].map(([lbl, val, col]) => `
        <div class="card-elev p-2">
          <div class="text-[10px] text-slate-400">${lbl}</div>
          <div class="text-xs font-mono-num font-bold mt-0.5 ${col}">${val}</div>
        </div>
      `).join("");

      const dpr = window.devicePixelRatio || 1;
      const w = cv.clientWidth || 640, h = cv.clientHeight || 380;
      cv.width = w * dpr; cv.height = h * dpr;
      const ctx = cv.getContext("2d");
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      const padL = 44, padR = 26, padT = 32, padB = 42;
      const plotW = w - padL - padR, plotH = h - padT - padB;
      const toX = (xv) => padL + ((xv + 1.12) / 2.24) * plotW;
      const toY = (yv) => padT + ((1.12 - yv) / 2.24) * plotH;

      // Crosshair axes
      ctx.strokeStyle = "#1e293b";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(toX(0), padT); ctx.lineTo(toX(0), h - padB);
      ctx.moveTo(padL, toY(0)); ctx.lineTo(w - padR, toY(0));
      ctx.stroke();
      ctx.setLineDash([]);

      // Explicit Axis Titles & Sector Pole Labels
      const ax = (wDisp.axes && (isRmt ? wDisp.axes.rmt : wDisp.axes.ret)) || {};
      ctx.font = "10px ui-monospace, monospace";
      ctx.fillStyle = "#94a3b8";
      ctx.textAlign = "center";
      ctx.fillText(ax.x_title || (isRmt ? "RMT Residual Axis 1" : "63d Return Correlation Axis 1"), padL + plotW / 2, h - 10);
      ctx.fillStyle = "#64748b";
      ctx.textAlign = "left";
      ctx.fillText(`← ${ax.x_neg || "-"}`, padL, h - 25);
      ctx.textAlign = "right";
      ctx.fillText(`${ax.x_pos || "+"} →`, w - padR, h - 25);

      ctx.textAlign = "center";
      ctx.fillStyle = "#64748b";
      ctx.fillText(`↑ ${ax.y_pos || "+"}`, padL + plotW / 2, padT - 10);
      ctx.save();
      ctx.translate(14, padT + plotH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(ax.y_title || (isRmt ? "RMT Residual Axis 2" : "63d Return Correlation Axis 2"), 0, 0);
      ctx.restore();
      ctx.textAlign = "left";

      // Interpolate current screen coordinates for all stocks
      const nPts = w0.points.length;
      const curCoords = [];
      for (let j = 0; j < nPts; j++) {
        const p0 = w0.points[j], p1 = w1.points[j], pD = wDisp.points[j];
        const x0 = p0[xKey] ?? p0.x, x1 = p1[xKey] ?? p1.x;
        const y0 = p0[yKey] ?? p0.y, y1 = p1[yKey] ?? p1.y;
        curCoords.push({
          cx: toX(x0 + frac * (x1 - x0)),
          cy: toY(y0 + frac * (y1 - y0)),
          cid: isRmt ? pD.rmt_cluster : pD.ret_cluster,
          pt: pD,
        });
      }

      // Draw translucent shaded convex-hull envelopes around each non-noise cluster!
      const byCluster = new Map();
      for (const item of curCoords) {
        if (item.cid < 0) continue;
        if (!byCluster.has(item.cid)) byCluster.set(item.cid, []);
        byCluster.get(item.cid).push({ x: item.cx, y: item.cy });
      }
      for (const [cid, cPts] of byCluster.entries()) {
        if (cPts.length < 3) continue;
        const col = clusterColor(cid);
        const hull = convexHull2D(cPts);
        if (hull.length < 3) continue;
        const meanX = hull.reduce((a, p) => a + p.x, 0) / hull.length;
        const meanY = hull.reduce((a, p) => a + p.y, 0) / hull.length;
        // Pad hull slightly outward so dots sit comfortably inside the shaded group region
        const padded = hull.map((p) => {
          const dx = p.x - meanX, dy = p.y - meanY;
          const d = Math.hypot(dx, dy) || 1;
          return { x: p.x + (dx / d) * 14, y: p.y + (dy / d) * 14 };
        });
        ctx.beginPath();
        padded.forEach((p, idx) => idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y));
        ctx.closePath();
        ctx.fillStyle = col;
        ctx.globalAlpha = 0.11;
        ctx.fill();
        ctx.globalAlpha = 0.45;
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.25;
        ctx.stroke();
        ctx.globalAlpha = 1.0;

        // Inline cluster group badge at centroid
        const gInfo = groups.find((g) => g.id === cid);
        if (gInfo) {
          ctx.font = "bold 10px ui-monospace, monospace";
          const tag = `${gInfo.short} (${gInfo.count})`;
          const tw = ctx.measureText(tag).width + 8;
          ctx.fillStyle = "rgba(8, 12, 20, 0.82)";
          ctx.fillRect(meanX - tw / 2, meanY - 8, tw, 15);
          ctx.fillStyle = col;
          ctx.textAlign = "center";
          ctx.fillText(tag, meanX, meanY + 3);
          ctx.textAlign = "left";
        }
      }

      // 4-week motion trails for held book positions
      for (let j = 0; j < nPts; j++) {
        if (!w0.points[j].held) continue;
        ctx.strokeStyle = "rgba(16, 185, 129, 0.42)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        for (let k = 0; k <= i0; k++) {
          const pk = evo.weeks[k].points[j];
          const px = toX(pk[xKey] ?? pk.x), py = toY(pk[yKey] ?? pk.y);
          if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.lineTo(curCoords[j].cx, curCoords[j].cy);
        ctx.stroke();
      }

      // Draw all points (unclustered & background first, active book on top)
      const hits = [];
      for (const passHeld of [false, true]) {
        for (let j = 0; j < nPts; j++) {
          const item = curCoords[j];
          if (Boolean(item.pt.held) !== passHeld) continue;
          const col = clusterColor(item.cid);
          ctx.beginPath();
          ctx.arc(item.cx, item.cy, passHeld ? 6.0 : 3.8, 0, Math.PI * 2);
          ctx.fillStyle = col;
          ctx.globalAlpha = passHeld ? 0.96 : (item.cid < 0 ? 0.42 : 0.78);
          ctx.fill();
          ctx.globalAlpha = 1.0;

          if (passHeld) {
            ctx.lineWidth = 2.0;
            ctx.strokeStyle = "#f8fafc";
            ctx.stroke();
            ctx.fillStyle = "#f1f5f9";
            ctx.font = "bold 10px ui-monospace, monospace";
            ctx.fillText(item.pt.ticker, item.cx + 8, item.cy + 3);
          }
          hits.push({ cx: item.cx, cy: item.cy, r: passHeld ? 9 : 6, pt: item.pt });
        }
      }
      state.evoHitTargets = hits;
    }

    function stopEvoPlay() {
      state.evoPlaying = false;
      if (state.evoRafId) { cancelAnimationFrame(state.evoRafId); state.evoRafId = null; }
      const b = $("btn-evo-play");
      if (b) b.innerHTML = "&#9654; Play 4W";
    }

    function toggleEvoPlay() {
      if (state.evoPlaying) { stopEvoPlay(); return; }
      const evo = state.lastClusterEvo;
      if (!evo || !evo.available || !evo.weeks || evo.weeks.length < 2) return;
      state.evoPlaying = true;
      $("btn-evo-play").innerHTML = "&#9646;&#9646; Pause";
      if (state.evoPos >= evo.weeks.length - 1.02) state.evoPos = 0.0;
      state.evoLastTs = performance.now();
      const step = (ts) => {
        if (!state.evoPlaying) return;
        const dtSec = Math.min(0.1, (ts - state.evoLastTs) / 1000.0);
        state.evoLastTs = ts;
        state.evoPos += dtSec * 0.85;
        const maxIdx = evo.weeks.length - 1;
        if (state.evoPos >= maxIdx) {
          state.evoPos = maxIdx;
          $("inp-evo-week").value = String(state.evoPos);
          drawClusterEvoFrame();
          stopEvoPlay();
          return;
        }
        $("inp-evo-week").value = String(state.evoPos);
        drawClusterEvoFrame();
        state.evoRafId = requestAnimationFrame(step);
      };
      state.evoRafId = requestAnimationFrame(step);
    }

    function buildQueryParams(asOfOverride) {
      const q = new URLSearchParams({
        model_id: state.modelId,
        as_of_date: asOfOverride || state.asOfDate,
        max_positions: String(state.maxPositions),
        max_adds: String(state.maxAdds),
        entry_z_threshold: String(state.entryZThreshold),
        capital: String(state.capital),
        mode: state.mode,
        max_per_sector: String(state.maxPerSector),
        min_mdv_m: String(state.minMdvM),
        max_tail_risk_pct: String(state.maxTailRiskPct),
        sector: state.sector,
        search: state.search,
      });
      if (state.sleeveWeightsOverride) q.set("sleeve_weights", JSON.stringify(state.sleeveWeightsOverride));
      if (Object.values(state.factorTiltsOverride).some((v) => Math.abs(v) > 1e-4)) {
        q.set("factor_tilts", JSON.stringify(state.factorTiltsOverride));
      }
      return q;
    }

    async function loadScreenerOnly() {
      if (!IS_LIVE) { renderScreener(STATIC_BUNDLE.screener); return; }
      const data = await apiJson(`/api/screener?${buildQueryParams().toString()}`);
      renderScreener(data);
    }

    async function loadAll(includeOverview = true) {
      if (!IS_LIVE) {
        renderScreener(STATIC_BUNDLE.screener);
        if (includeOverview) {
          renderOverview(STATIC_BUNDLE.overview);
          if (STATIC_BUNDLE.audit) renderObservatoryAudit(STATIC_BUNDLE.audit);
          if (STATIC_BUNDLE.cluster_evolution) renderClusterEvolution(STATIC_BUNDLE.cluster_evolution);
        }
        return;
      }
      await loadScreenerOnly();
      if (includeOverview) {
        const asOf = state.lastScreener.meta.as_of_date;
        const heldCsv = (state.lastScreener.blotter.positions || []).map((p) => p.ticker).join(",");
        const [ov, aud, evo] = await Promise.all([
          apiJson(`/api/overview?model_id=${encodeURIComponent(state.modelId)}&as_of_date=${encodeURIComponent(asOf)}`),
          apiJson(`/api/observatory_audit?${buildQueryParams(asOf).toString()}`),
          apiJson(`/api/cluster_evolution?model_id=${encodeURIComponent(state.modelId)}&as_of_date=${encodeURIComponent(asOf)}&held_tickers=${encodeURIComponent(heldCsv)}`),
        ]);
        renderOverview(ov);
        renderObservatoryAudit(aud);
        renderClusterEvolution(evo);
      }
    }

    function exportBlotterCsv() {
      if (!state.lastScreener) return;
      const b = state.lastScreener.blotter, m = state.lastScreener.meta;
      const hdr = ["as_of_date", "entry_timestamp_et", "exit_eligible_et", "status", "order_action", "ticker", "sector", "entry_date", "days_held", "shares_held", "entry_px", "ref_close", "entry_cost_usd", "current_value_usd", "unrealized_pnl_usd", "max_gap_guard_pct", "market_beta", "z_score", "alpha_2w_bps", "upside_p90_2w_pct", "downside_cvar95_2w_pct", "primary_drivers"];
      const lines = [hdr.join(",")];
      for (const r of (b.positions || [])) {
        const drv = (r.drivers || []).map((d) => `${d.label}:${d.z}`).join(";");
        lines.push([m.as_of_date, m.entry_timestamp_et, m.exit_timestamp_et, r.status, `"${r.order_action}"`, r.ticker, r.sector, r.entry_date, r.holding_days, r.shares_held, r.entry_px, r.raw_close, r.entry_cost_usd, r.current_value_usd, r.unrealized_pnl_usd, r.max_gap_guard_pct, r.market_beta, r.z_score, r.alpha_2w_bps, r.upside_p90_2w_pct, r.downside_cvar95_2w_pct, `"${drv}"`].join(","));
      }
      const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
      const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
      a.download = `rolling_long_2w_${m.model_id}_${m.as_of_date}.csv`; a.click();
    }

    function bindEvents() {
      let dbt = null;
      const trig = () => { clearTimeout(dbt); dbt = setTimeout(() => loadAll(true), 150); };

      $("sel-model").addEventListener("change", (e) => {
        state.modelId = e.target.value; state.asOfDate = "latest";
        state.sleeveWeightsOverride = null; state.factorTiltsOverride = {}; state.studioBuiltModel = null;
        loadAll(true);
      });
      $("sel-date").addEventListener("change", (e) => { state.asOfDate = e.target.value; loadAll(true); });
      $("btn-prev-date").addEventListener("click", () => { const i = state.availableDates.indexOf($("sel-date").value); if (i > 0) { state.asOfDate = state.availableDates[i - 1]; loadAll(true); } });
      $("btn-next-date").addEventListener("click", () => { const i = state.availableDates.indexOf($("sel-date").value); if (i >= 0 && i < state.availableDates.length - 1) { state.asOfDate = state.availableDates[i + 1]; loadAll(true); } });
      $("btn-latest-date").addEventListener("click", () => { state.asOfDate = "latest"; loadAll(true); });
      $("btn-refresh").addEventListener("click", async () => { await apiJson("/api/refresh", { method: "POST" }); await initModels(); await loadAll(true); });
      $("btn-toggle-studio").addEventListener("click", () => $("studio-panel").classList.toggle("hidden"));

      $("btn-preset-resilient").addEventListener("click", () => {
        state.sleeveWeightsOverride = { accrual_conservatism: 0.55, quality_value: 0.45, sue_pead: 0.0, earnings_peer_lead_lag: 0.0 };
        state.studioBuiltModel = null;
        loadAll(true);
      });
      $("btn-preset-reset").addEventListener("click", () => {
        state.sleeveWeightsOverride = null; state.factorTiltsOverride = {}; state.studioBuiltModel = null;
        loadAll(true);
      });

      $("inp-max-pos").addEventListener("input", (e) => { state.maxPositions = Number(e.target.value); $("val-max-pos").textContent = String(state.maxPositions); trig(); });
      $("inp-max-adds").addEventListener("input", (e) => { state.maxAdds = Number(e.target.value); $("val-max-adds").textContent = String(state.maxAdds); trig(); });
      $("inp-capital").addEventListener("input", (e) => { const v = Number(e.target.value); if (v >= 1000) { state.capital = v; trig(); } });
      $("sel-mode").addEventListener("change", (e) => { state.mode = e.target.value; loadAll(true); });
      $("sel-z-floor").addEventListener("change", (e) => { state.entryZThreshold = Number(e.target.value); loadAll(true); });
      $("sel-sector").addEventListener("change", (e) => { state.sector = e.target.value; loadAll(true); });
      $("sel-sec-cap").addEventListener("change", (e) => { state.maxPerSector = Number(e.target.value); loadAll(true); });
      $("inp-min-mdv").addEventListener("input", (e) => { state.minMdvM = Number(e.target.value) || 0; trig(); });
      $("sel-tail-cap").addEventListener("change", (e) => { state.maxTailRiskPct = Number(e.target.value) || 100; loadAll(true); });
      $("inp-search").addEventListener("input", (e) => { state.search = e.target.value; loadScreenerOnly(); });

      $("btn-export-csv").addEventListener("click", exportBlotterCsv);
      $("btn-close-drawer").addEventListener("click", closeDrawer);
      $("drawer-backdrop").addEventListener("click", closeDrawer);
      window.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });

      $("btn-evo-play").addEventListener("click", toggleEvoPlay);
      $("inp-evo-week").addEventListener("input", (e) => { stopEvoPlay(); state.evoPos = Number(e.target.value); drawClusterEvoFrame(); });
      $("btn-evo-rmt").addEventListener("click", () => {
        state.evoColorMode = "rmt";
        $("btn-evo-rmt").className = "px-2.5 py-1 bg-purple-500/25 text-purple-200 font-semibold";
        $("btn-evo-ret").className = "px-2.5 py-1 bg-slate-900 text-slate-400 hover:text-slate-200";
        drawClusterEvoFrame();
      });
      $("btn-evo-ret").addEventListener("click", () => {
        state.evoColorMode = "ret";
        $("btn-evo-ret").className = "px-2.5 py-1 bg-sky-500/25 text-sky-200 font-semibold";
        $("btn-evo-rmt").className = "px-2.5 py-1 bg-slate-900 text-slate-400 hover:text-slate-200";
        drawClusterEvoFrame();
      });
      const cvEvo = $("cv-cluster-evo");
      cvEvo.addEventListener("mousemove", (e) => {
        const rect = cvEvo.getBoundingClientRect();
        const mx = e.clientX - rect.left, my = e.clientY - rect.top;
        const hit = (state.evoHitTargets || []).find((h) => Math.hypot(h.cx - mx, h.cy - my) <= h.r + 3);
        const tt = $("evo-tooltip");
        if (!hit) { tt.classList.add("hidden"); return; }
        const p = hit.pt;
        tt.innerHTML = `<div class="font-bold text-slate-100">${p.ticker} ${p.held ? '<span class="text-emerald-400">(IN BOOK)</span>' : ""}</div><div class="text-slate-400">${p.sector}</div><div>Return Group: <span class="text-sky-300">${p.ret_group_label || (p.ret_cluster === -1 ? "Idiosyncratic" : "C" + p.ret_cluster)}</span></div><div>RMT Group: <span class="text-purple-300">${p.rmt_group_label || (p.rmt_cluster === -1 ? "Idiosyncratic" : "R" + p.rmt_cluster)}</span></div><div class="text-slate-400">Top RMT: ${p.dom_rmt}</div>`;
        tt.style.left = `${Math.min(rect.width - 210, mx + 12)}px`;
        tt.style.top = `${Math.max(8, my - 12)}px`;
        tt.classList.remove("hidden");
      });
      cvEvo.addEventListener("mouseleave", () => $("evo-tooltip").classList.add("hidden"));

      document.querySelectorAll(".tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const target = btn.dataset.tab;
          state.activeTab = target;
          document.querySelectorAll(".tab-btn").forEach((b) => {
            const active = b.dataset.tab === target;
            b.className = active
              ? "tab-btn px-3.5 py-1.5 text-xs font-semibold rounded-md bg-sky-500/20 text-sky-300 border border-sky-500/40"
              : "tab-btn px-3.5 py-1.5 text-xs font-semibold rounded-md bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200";
          });
          ["blotter", "screener", "observatory", "glossary"].forEach((t) => $(`tab-${t}`).classList.toggle("hidden", t !== target));
          if (target === "observatory") {
            setTimeout(() => {
              if (state.lastOverview) renderOverview(state.lastOverview);
              if (state.lastAudit) renderObservatoryAudit(state.lastAudit);
              if (state.lastClusterEvo) drawClusterEvoFrame();
            }, 30);
          }
        });
      });

      document.querySelectorAll("#tab-screener th[data-sort]").forEach((th) => {
        th.addEventListener("click", () => {
          const k = th.dataset.sort;
          if (state.sortKey === k) state.sortAsc = !state.sortAsc; else { state.sortKey = k; state.sortAsc = k === "ticker" || k === "sector"; }
          if (state.lastScreener) renderScreenerTable(state.lastScreener.universe_screener || []);
        });
      });

      window.addEventListener("resize", () => {
        if (state.activeTab === "observatory") {
          if (state.lastOverview) renderOverview(state.lastOverview);
          if (state.lastAudit) renderObservatoryAudit(state.lastAudit);
          if (state.lastClusterEvo) drawClusterEvoFrame();
        }
      });
    }

    (async () => { bindEvents(); connectSSE(); await initModels(); await loadAll(true); })();
  </script>
</body>
</html>
"""


def render_live_screener_html(static_payload: Optional[dict[str, Any]] = None) -> str:
    """Render the Dark-Mode Interactive Long-Only Rolling 2-Week Factor Screener HTML page."""
    payload_json = "null" if static_payload is None else json.dumps(static_payload, separators=(",", ":"))
    return _UI_TEMPLATE.replace("__STATIC_PAYLOAD_JSON__", payload_json)
