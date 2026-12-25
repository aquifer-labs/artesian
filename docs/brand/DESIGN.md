---
name: Artesian Design System & Aquifer Labs Brand Identity
product: Artesian (Aquifer Labs)
sibling: Arisoo (v0.4.5+)
version: "2.0.0"
status: Active (Wave W6 — BRAND-01..04)
mode: Operate / Read
platforms:
  - GitHub README & Docs (Light/Dark <picture> SVGs)
  - macOS / iOS / Web App Icons (Liquid Glass squircle, RGBA)
  - Arisoo Memory Observatory Tab (Light/Dark semantic CSS tokens)
  - CLI / Gauge / Social & Launch Cards
contrast_floor: "WCAG 2.2 AA (>= 4.5:1 normal text, >= 3.0:1 large text & UI marks)"
---

# Artesian Design System — Headgate Spillway Edition (`v2.0.0`)

**Archetype & Surface Mode:** Precision hydrological engineering tool — **Operate** (Arisoo Memory Observatory, CLI gauge, node/edge inspectors) and **Read** (GitHub README, architecture specs, OKF 0.3 concept bundles). High-signal, flat opaque content surfaces beneath restrained floating Liquid Glass chrome.

> **Visual anchor:** The **Headgate Spillway** — an asymmetric curved arch dam and open sluice bay channeling a calm Pressurized Cerulean upper reservoir across two low horizontal Aquifer Mineral Teal lock terraces into a tranquil full-width tailrace basin. Aligned with Artesian's crate vocabulary (`headgate`, `headrace`, `basin`, `flume`, `aquifer`) and designed as the Swiss-minimalist sibling to shipped **Arisoo (`v0.4.5+`)**.

---

## 1. Aquifer Labs Sibling Brand Architecture

| Brand | Domain & Role | Silhouette / Mark | Dominant Hue | Secondary Signal | Surface Character |
|---|---|---|---|---|---|
| **Aquifer Labs** *(Parent Studio)* | Open-source local-first knowledge & data systems | Horizontal saturated aquifer band with 3 suspended droplets between caprock & bedrock, gentle surface seep above | Pressurized Cerulean `#0284C7` | Aquifer Mineral Teal `#0D9488` | Neutral slate stone & porcelain |
| **Artesian** *(Memory Engine)* | Boundary-isolated context governor & agent memory (`Rust 2024` / `OKF 0.3` / `Qdrant`) | **Headgate Spillway:** wide asymmetric curved arch dam + open rectangular sluice bay releasing a stepped horizontal cascade into a calm tailrace basin | **Pressurized Cerulean** (`#0284C7` mark / `#0369A1` AA text / `#38BDF8` dark) | **Aquifer Mineral Teal** (`#0D9488` mark / `#0F766E` AA text / `#2DD4BF` dark) | **Porcelain Limestone** (`#FAFBFD`) & **Deep Basalt** (`#0B1117`) |
| **Arisoo** *(Lakehouse & Observatory)* | Native `Swift` DuckDB/DuckLake engine, LLM Wiki & read-only Memory Observatory | Continuous **Han River S-estuary curves** clipped inside a rounded square | **Royal Cobalt** (`#1D56B8` -> `#0047A0`) | **Mineral Crimson** (`#CD2E3A` top-right crest) | Cool porcelain (`#FCFDFE` / `#EBF0F6`) |

### Strict Negative Constraints

- No vertical poles, rods, tubes, spires, or centered teardrops/bulbs in Artesian marks or hero motifs.
- No generic AI tropes (brains, neural meshes, neon circuits, gears, magic wands, or sparkle glyphs).
- No zero-offset neon glows.
- No glassmorphism in content layers: blur and translucency belong exclusively to floating navigation/control chrome and Tier A app-icon renders. Memory lists, graph canvases, tables, and Markdown docs sit on opaque surfaces.
- No Arisoo S-curve or crimson crest leakage into Artesian marks.

---

## 2. Asset Inventory (`docs/brand/`)

| File | Tier | Purpose |
|---|---|---|
| `artesian-icon-light.png` | Tier A | `1024x1024` 32-bit RGBA Porcelain Limestone squircle icon (`(0,0,0,0)` corners) |
| `artesian-icon-dark.png` | Tier A | `1024x1024` 32-bit RGBA Deep Basalt squircle icon (`(0,0,0,0)` corners) |
| `artesian-headgate-mark.svg` | Tier B | 5-shape geometric mark clipped to rounded square (`x=10, y=10, w=44, h=44, rx=12.5`) |
| `artesian-mark-mono.svg` | Tier B | `currentColor` monochrome template (`1.0` water / `0.52` monoliths, crisp at `16px`/`20px`) |
| `artesian-hero-light.svg` / `artesian-hero-dark.svg` | Tier B | GitHub README `<picture>` hero banners (`1200x280`, Headgate motif, `Cargo.toml` version) |
| `artesian-badges.svg` / `artesian-badges-dark.svg` | Tier B | Compact status pill strip (`704x28`, `Cargo.toml` version) |
| `artesian-architecture.svg` / `artesian-architecture-dark.svg` | Tier B | Boundary-isolated 4-column architecture diagram (`1080x390`) |
| `aquifer-labs-family.svg` | Tier B | Sibling lockup: `Aquifer Labs` parent + `Artesian` Headgate + `Arisoo` `v0.4.5+` |
| `social-og-light.png` / `social-og-dark.png` | Tier A/B | `1200x630` Open Graph launch cards |
| `tokens.css` | Tokens | Canonical CSS custom properties (`:root`, `[data-theme="dark"]`, `prefers-color-scheme: dark`) |

### Light-Mode Small-Mark Contrast Lock (`artesian-headgate-mark.svg`)

Flat `#2DD4BF` measures only **`1.80:1`** on `#FAFBFD` (`1.86:1` on `#FFFFFF`), failing WCAG 1.4.11 (`>= 3.0:1`) for small marks (`<= 20px`). Similarly, `#38BDF8` measures **`2.07:1`** on `#FAFBFD`. Default (light-safe) stops in `artesian-headgate-mark.svg` therefore use:

- Reservoir gradient: `#0284C7` (`3.96:1` on `#FAFBFD`, `4.63:1` on `#0B1117`) -> `#0369A1` (`5.73:1` light, `3.20:1` dark)
- Primary spillway ribbon: `#0D9488` (`3.62:1` on `#FAFBFD`, `5.07:1` on `#0B1117`)
- Lower lock terrace step: `#0F766E` (`5.29:1` on `#FAFBFD`, `3.47:1` on `#0B1117`)
- Tailrace basin gradient: `#0D9488` -> `#0F766E`
- Dam monoliths: `#64748B` (`4.60:1` light, `3.99:1` dark) -> `#475569` (`7.32:1` light)

Inside `@media (prefers-color-scheme: dark)`, the SVG shifts to luminous `#38BDF8` -> `#0284C7` (reservoir), `#2DD4BF` (`10.19:1` on `#0B1117`, ribbon), `#0D9488` (lower step), `#2DD4BF` -> `#0D9488` (tailrace), and `#94A3B8` -> `#64748B` (monoliths). Renderers that ignore inline `<style>` still receive `>= 3.20:1` contrast on both light and dark surfaces.

---

## 3. Verified WCAG 2.2 Contrast Matrix (Python-Computed)

All ratios below were computed using the WCAG 2.2 relative luminance formula (`sRGB` linearization, alpha composited where noted).

### Base Surface & Accent Tokens — Light (`#FAFBFD` ground, `#FFFFFF` surface)

| Token / Pairing | Foreground | Background | Measured Ratio | Level |
|---|---|---|---|---|
| `text` on `bg` | `#0F1922` | `#FAFBFD` | **17.15:1** | AAA |
| `text` on `surface` | `#0F1922` | `#FFFFFF` | **17.76:1** | AAA |
| `text-secondary` on `bg` | `#475569` | `#FAFBFD` | **7.32:1** | AAA |
| `text-secondary` on `surface` | `#475569` | `#FFFFFF` | **7.58:1** | AAA |
| `text-muted` on `bg` | `#576574` | `#FAFBFD` | **5.76:1** | AA |
| `text-muted-sunken` on `surface-sunken` | `#52606F` | `#F2F6F8` | **5.92:1** | AA |
| `cerulean` (UI marks only) on `bg` | `#0284C7` | `#FAFBFD` | **3.96:1** | 1.4.11 UI |
| `cerulean` (UI marks only) on `surface` | `#0284C7` | `#FFFFFF` | **4.10:1** | 1.4.11 UI |
| `cerulean-text` on `bg` | `#0369A1` | `#FAFBFD` | **5.73:1** | AA |
| `cerulean-text` on `surface` | `#0369A1` | `#FFFFFF` | **5.93:1** | AA |
| `accent-contrast` on `cerulean-text` | `#FFFFFF` | `#0369A1` | **5.93:1** | AA |
| `teal` (UI marks only) on `bg` | `#0D9488` | `#FAFBFD` | **3.62:1** | 1.4.11 UI |
| `teal` (UI marks only) on `surface` | `#0D9488` | `#FFFFFF` | **3.74:1** | 1.4.11 UI |
| `teal-text` on `bg` | `#0F766E` | `#FAFBFD` | **5.29:1** | AA |
| `teal-text` on `surface` | `#0F766E` | `#FFFFFF` | **5.47:1** | AA |
| `accent-contrast` on `teal-text` | `#FFFFFF` | `#0F766E` | **5.47:1** | AA |

### Base Surface & Accent Tokens — Dark (`#0B1117` ground, `#131C26` surface)

| Token / Pairing | Foreground | Background | Measured Ratio | Level |
|---|---|---|---|---|
| `text` on `bg` | `#E8F0F6` | `#0B1117` | **16.47:1** | AAA |
| `text` on `surface` | `#E8F0F6` | `#131C26` | **14.92:1** | AAA |
| `text-secondary` on `bg` | `#9CB0C0` | `#0B1117` | **8.48:1** | AAA |
| `text-secondary` on `surface` | `#9CB0C0` | `#131C26` | **7.68:1** | AAA |
| `text-muted` on `bg` | `#7E93A6` | `#0B1117` | **5.97:1** | AA |
| `text-muted` on `surface` | `#7E93A6` | `#131C26` | **5.41:1** | AA |
| `cerulean` on `bg` | `#38BDF8` | `#0B1117` | **8.86:1** | AAA |
| `cerulean-text` on `surface` | `#38BDF8` | `#131C26` | **8.02:1** | AAA |
| `accent-contrast` on `cerulean` | `#061926` | `#38BDF8` | **8.34:1** | AAA |
| `teal` on `bg` | `#2DD4BF` | `#0B1117` | **10.19:1** | AAA |
| `teal-text` on `surface` | `#2DD4BF` | `#131C26` | **9.23:1** | AAA |
| `strata-slate` on `bg` | `#64748B` | `#0B1117` | **3.99:1** | 1.4.11 UI |
| `strata-slate` on `surface` | `#64748B` | `#131C26` | **3.61:1** | 1.4.11 UI |

### Semantic Memory Tier Chips (`T0`–`T4`)

| Tier | Light (`fg` / `bg`) | Light Ratio | Dark (`fg` / `bg`) | Dark Ratio |
|---|---|---|---|---|
| **T0 Working** | `#334155` / `#EEF2F6` | **9.20:1** | `#CBD5E1` / `#1E293B` | **9.85:1** |
| **T1 Short-Term** | `#0369A1` / `#E0F2FE` | **5.17:1** | `#7DD3FC` / `#0C2D42` | **8.57:1** |
| **T2 Long-Term** | `#0F766E` / `#CCFBF1` | **4.86:1** | `#5EEAD4` / `#0C3331` | **9.26:1** |
| **T3 OKF 0.3 Canonical** | `#1D4ED8` / `#DBEAFE` | **5.49:1** | `#93C5FD` / `#172554` | **8.15:1** |
| **T4 Cold Archive (text)** | `#475569` / `#F1F5F9` | **6.92:1** | `#94A3B8` / `#18212B` | **6.34:1** |

**T4 Cold Archive dot (`opacity: 0.75`) — alpha-composited verification:**

| Theme | Dot Color @ `0.75` | Against | Composited Hex | Measured Ratio |
|---|---|---|---|---|
| Light | `#475569` | Chip `#F1F5F9` | `#727D8D` | **3.81:1** (passes 1.4.11 `>= 3.0:1`) |
| Light | `#475569` | Ground `#FAFBFD` | — | **3.96:1** (passes 1.4.11 `>= 3.0:1`) |
| Dark | `#94A3B8` | Chip `#18212B` | `#758295` | **4.17:1** (passes 1.4.11 `>= 3.0:1`) |
| Dark | `#94A3B8` | Surface `#131C26` | — | **4.35:1** (passes 1.4.11 `>= 3.0:1`) |
| Dark | `#94A3B8` | Ground `#0B1117` | — | **4.61:1** (passes 1.4.11 `>= 3.0:1`) |

*Note:* Keep T4 pill text at full `opacity: 1.0` (`6.92:1` light / `6.34:1` dark) and apply `opacity: 0.75` to the ghost dot only (even at whole-pill `0.85` opacity, fg/bg remains `4.76:1` light on `#FFFFFF` and `4.93:1` dark on `#0B1117`).

### Semantic OKF Trust, TTL & Governance Chips

| Chip | Light (`fg` / `bg`) | Light Ratio | Dark (`fg` / `bg`) | Dark Ratio |
|---|---|---|---|---|
| `human-reviewed` | `#166534` / `#DCFCE7` | **6.49:1** | `#86EFAC` / `#0E2D1C` | **10.60:1** |
| `machine-confirmed` | `#0369A1` / `#E0F2FE` | **5.17:1** | `#7DD3FC` / `#0C2D42` | **8.57:1** |
| `unverified` | `#92400E` / `#FEF3C7` | **6.37:1** | `#FCD34D` / `#332208` | **10.61:1** |
| `stale` | `#9A3412` / `#FFEDD5` | **6.38:1** | `#FDBA74` / `#361A0A` | **9.51:1** |
| `contradicts` | `#991B1B` / `#FEE2E2` | **6.80:1** | `#FCA5A5` / `#3B1215` | **8.62:1** |
| `immutable` | `#3730A3` / `#E0E7FF` | **8.06:1** | `#A5B4FC` / `#1E1B4B` | **8.02:1** |

---

## 4. Arisoo Memory Observatory Visual Language

| Element | Shape & Stroke Grammar | Token |
|---|---|---|
| **T0 Working** | Dashed circle | `--at-tier-t0-*` |
| **T1 Short-Term** | Hollow ring + TTL countdown arc | `--at-tier-t1-*` |
| **T2 Long-Term** | Solid filled circle + bounded decay ring `[0.3x..1.5x]` | `--at-tier-t2-*` |
| **T3 OKF 0.3 Canonical** | Hexagonal shield + outer trust ring (decay-exempt) | `--at-tier-t3-*` + `--at-status-human-*` ring when human-verified |
| **T4 Cold Archive** | Muted ghost dot (`opacity: 0.75`, hidden on `latest_only=true`) | `--at-tier-t4-*` |
| **`contradicts`** | Crimson double-dash edge with `7d SLA` badge when overdue | `--at-status-contradicts-*` |
| **`evidenced_by`** | Dotted link to square evidence glyph (external validated evidence only) | `--at-teal-text` |

All views respect `prefers-reduced-transparency: reduce` (solid opaque `--at-surface` + border) and `prefers-reduced-motion: reduce` (instant swap, no bounce).

---

## 5. Typography, Spacing & Motion

- **Sans:** `-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", system-ui, sans-serif`
- **Mono:** `"SF Mono", ui-monospace, "JetBrains Mono", Menlo, monospace` (`tabular-nums` on counts, scores, TTLs, latencies, and timestamps)
- **Scale:** Display `48px/1.08/700`, H1 `28px/1.18/650`, H2 `18px/1.30/620`, Body `15px/1.55/400`, UI `13.5px/1.40/500`, Dense `12px/1.35/500` (tables/chips only), Code `12.5px/1.48/500`
- **Grid & Radii:** `4/8/12/16/24/32/48`, `44px` minimum touch target, `chip 6px`, `control 8px`, `card 12px`, `modal 16px`, `sheet 20px`, app-icon squircle `22.5%`
- **Motion:** `cubic-bezier(0.22, 1, 0.36, 1)`, micro `140ms`, sheet `240ms`, compositor-only (`transform`, `opacity`, `clip-path`)
