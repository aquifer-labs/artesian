---
name: Artesian Design System & Aquifer Labs Brand Identity
product: Artesian (Aquifer Labs)
sibling: Arisoo (v0.5.1)
version: "2.1.0"
status: Active (Rising Spring Redesign)
mode: Operate / Read
platforms:
  - GitHub README & Docs (Light/Dark <picture> SVGs)
  - macOS / iOS / Web App Icons (Liquid Glass superellipse squircle, RGBA)
  - Arisoo Memory Observatory Tab (Light/Dark semantic CSS tokens)
  - CLI / Gauge / Social & Launch Cards
contrast_floor: "WCAG 2.2 AA (>= 4.5:1 normal text, >= 3.0:1 large text & UI marks)"
---

# Artesian Design System — Rising Spring Edition (`v2.1.0`)

**Archetype & Surface Mode:** Precision hydrological engineering tool — **Operate** (Arisoo Memory Observatory, CLI gauge, node/edge inspectors) and **Read** (GitHub README, architecture specs, OKF 0.3 concept bundles). High-signal, flat opaque content surfaces beneath restrained floating Liquid Glass chrome.

> **Visual anchor:** The **Rising Spring** — pure artesian water rising naturally under pressure between two geological strata, forming a refined, subtle organic **`A`** silhouette with crisp negative space. Composed from **4 flowing bezier curves** inside a balanced `64×64` canvas (`10..54` safe zone), replacing the former boxy Headgate Spillway rectangle motif as a calm, sculptural sibling to **Arisoo (`v0.5.1`)**.

---

## 1. Aquifer Labs Sibling Brand Architecture

| Brand | Domain & Role | Silhouette / Mark | Dominant Hue | Secondary Signal | Surface Character |
|---|---|---|---|---|---|
| **Aquifer Labs** *(Parent Studio)* | Open-source local-first knowledge & data systems | Horizontal saturated aquifer band with 3 suspended droplets between caprock & bedrock, gentle surface seep above | Pressurized Cerulean `#0284C7` | Aquifer Mineral Teal `#0D9488` | Neutral slate stone & porcelain |
| **Artesian** *(Memory Engine, `v0.8.1`)* | Boundary-isolated context governor & agent memory (`Rust 2024` / `OKF 0.3` / `Qdrant`) | **Rising Spring:** 4 clean flowing bezier paths — two sweeping artesian water wings framing a central upwelling core above a curved geological stratum arc, forming a subtle organic `A` | **Pressurized Cerulean** (`#0284C7` light / `#38BDF8` dark, `#0369A1` AA text) | **Luminous Mineral Cyan** (`#0891B2` small-mark safe / `#06B6D4` crest highlight / `#67E8F9` dark) + cool-slate stratum | **Porcelain Limestone** (`#FAFBFD`) & **Deep Basalt** (`#0B1117`) |
| **Arisoo** *(Lakehouse & Observatory, `v0.5.1`)* | Native `Swift` DuckDB/DuckLake engine, LLM Wiki & read-only Memory Observatory | Continuous **Han River S-estuary curves** clipped inside a rounded square | **Royal Cobalt** (`#1D56B8` -> `#0047A0`) | **Mineral Crimson** (`#CD2E3A` top-right crest) | Cool porcelain (`#FCFDFE` / `#EBF0F6`) |

### Strict Negative Constraints

- No boxes, pipes, valves, sluice gates, dam rectangles, vertical poles, tubes, or centered teardrops/bulbs in Artesian marks.
- No generic AI tropes (brains, neural meshes, neon circuits, gears, magic wands, or sparkle glyphs).
- No zero-offset neon glows.
- No glassmorphism in content layers: blur and translucency belong exclusively to floating navigation/control chrome and Tier A app-icon renders. Memory lists, graph canvases, tables, and Markdown docs sit on opaque surfaces.
- No Arisoo S-curve or crimson crest leakage into Artesian marks.

---

## 2. Canonical Geometry (`viewBox="0 0 64 64"`, safe zone `10..54`)

All Tier B vector marks and Tier A sculptural app icons derive from the same 4 symmetric flowing bezier paths (`x ∈ [10.0, 54.0]`, `y ∈ [10.9, 52.5]`, optical center `cy ≈ 31.7`):

1. **Left rising artesian wing:** `M11.6 42.2 C13.5 27.4 20.4 15.0 29.0 11.2 C30.3 10.6 31.6 11.5 31.3 12.9 C29.0 23.0 24.3 33.4 19.0 42.2 C16.6 46.1 11.1 45.8 11.6 42.2 Z`
2. **Right rising artesian wing:** `M52.4 42.2 C50.5 27.4 43.6 15.0 35.0 11.2 C33.7 10.6 32.4 11.5 32.7 12.9 C35.0 23.0 39.7 33.4 45.0 42.2 C47.4 46.1 52.9 45.8 52.4 42.2 Z`
3. **Central rising pressurized spring core:** `M23.5 42.3 C26.3 35.0 28.9 28.8 30.8 25.8 C31.4 24.8 32.6 24.8 33.2 25.8 C35.1 28.8 37.7 35.0 40.5 42.3 C41.2 44.1 39.5 45.7 37.7 45.0 C35.8 44.2 33.9 43.8 32.0 43.8 C30.1 43.8 28.2 44.2 26.3 45.0 C24.5 45.7 22.8 44.1 23.5 42.3 Z`
4. **Grounding curved geological stratum arc:** `M11.2 49.4 C17.8 46.8 24.8 45.8 32.0 45.8 C39.2 45.8 46.2 46.8 52.8 49.4 C54.1 49.9 54.0 51.9 52.7 52.4 C52.2 52.6 51.7 52.6 51.2 52.4 C45.0 50.6 38.6 49.8 32.0 49.8 C25.4 49.8 19.0 50.6 12.8 52.4 C12.3 52.6 11.8 52.6 11.3 52.4 C10.0 51.9 9.9 49.9 11.2 49.4 Z`

---

## 3. Asset Inventory & Honest Render Provenance (`docs/brand/`)

| File | Tier | Purpose & Provenance |
|---|---|---|
| `artesian-icon-light.png` | Tier A | `1024x1024` 32-bit RGBA Porcelain Limestone superellipse (`n=4.5`, `r=412`) optical-glass squircle with `(0,0,0,0)` outer corners |
| `artesian-icon-dark.png` | Tier A | `1024x1024` 32-bit RGBA Deep Basalt superellipse (`n=4.5`, `r=412`) optical-glass squircle with `(0,0,0,0)` outer corners |
| `artesian-headgate-mark.svg` | Tier B | Canonical Rising Spring SVG mark (filename retained for existing doc links) with `@media (prefers-color-scheme: dark)` shift & WCAG-safe fallbacks |
| `artesian-mark.svg` | Tier B | Synced canonical Rising Spring SVG mark |
| `artesian-mark-mono.svg` | Tier B | `currentColor` monochrome template (`1.0` rising water / `0.56` geological stratum, crisp at `16px`/`20px`) |
| `artesian-hero-light.svg` / `artesian-hero-dark.svg` | Tier B | GitHub README `<picture>` hero banners (`1200x280`, Rising Spring motif, `v0.8.1` pill) |
| `artesian-badges.svg` / `artesian-badges-dark.svg` | Tier B | Compact status pill strip (`704x28`, `v0.8.1` pill) |
| `artesian-architecture.svg` / `artesian-architecture-dark.svg` | Tier B | Boundary-isolated 4-column architecture diagram (`1080x390`, Rising Spring header mark, `v0.8.1`) |
| `aquifer-labs-family.svg` | Tier B | Sibling lockup: `Aquifer Labs` parent + `Artesian` Rising Spring (`v0.8.1`) + `Arisoo` Han River S-estuary (`v0.5.1`) |
| `social-og-light.png` / `social-og-dark.png` | Tier A/B | `1200x630` Open Graph launch cards featuring new Tier A icon & crisp `v0.8.1` pill |
| `tokens.css` | Tokens | Canonical CSS custom properties (`:root`, `[data-theme="dark"]`, `prefers-color-scheme: dark`) |

> **Render Provenance Note:** No generative image tool (`image-generator` / Nano Banana) was exposed in the runtime environment during the `v2.1.0` redesign. Tier A `1024×1024` RGBA icons (`artesian-icon-light.png`, `artesian-icon-dark.png`) and `1200×630` Open Graph cards (`social-og-light.png`, `social-og-dark.png`) were therefore **deterministically rendered** from bespoke multi-layer SVG/CSS optical-glass compositions (superellipse squircle math, subsurface radial caustic blooms, clipped liquid specular highlights, soft vertical glass sheen, and generous `userSpaceOnUse` drop-shadow bounds) via headless Google Chrome (`--default-background-color=00000000` for RGBA icons), verified with Pillow for dimensions, RGBA mode, and strict `(0,0,0,0)` outer corners, and visually inspected at `16px`, `32px`, `64px`, `256px`, and full resolution.

### Small-Mark Contrast Lock (`artesian-headgate-mark.svg` & `artesian-mark.svg`)

Because luminous Mineral Cyan `#06B6D4` measures `2.34:1` on Porcelain `#FAFBFD` (below WCAG 1.4.11 `3.0:1`), `#06B6D4` is reserved **exclusively** for upper crest highlights in large-format hero banners, OG cards, and `1024px` optical-glass icons where the body is firmly anchored by `#0369A1` (`5.73:1`) and `#0284C7` (`3.96:1`). Compact vector marks (`artesian-headgate-mark.svg`, `artesian-mark.svg`) terminate at `#0891B2` in Light mode and use `#64748B` for the no-`<style>` stratum fallback:

- **Light default / no-`<style>` fallback:** `#0369A1` (`5.73:1` light / `3.20:1` dark) -> `#0284C7` (`3.96:1` light / `4.63:1` dark) -> `#0891B2` (`3.56:1` light / `5.15:1` dark); stratum `#64748B` (`4.60:1` light / `3.99:1` dark) -> `#475569` (`7.32:1` light)
- **Dark (`@media (prefers-color-scheme: dark)`):** `#0284C7` (`4.63:1`) -> `#38BDF8` (`8.86:1`) -> `#67E8F9` (`13.09:1`); stratum `#94A3B8` (`7.40:1`) -> `#CBD5E1` (`12.78:1`)

---

## 4. Verified WCAG 2.2 Contrast Matrix (Python-Computed)

All ratios below were computed using the WCAG 2.2 relative luminance formula (`sRGB` linearization, alpha composited where noted).

### Rising Spring Mark, Surface & Version Pill Tokens — Light (`#FAFBFD` ground, `#FFFFFF` surface)

| Token / Pairing | Foreground | Background | Measured Ratio | Level |
|---|---|---|---|---|
| `text` on `bg` | `#0F1922` | `#FAFBFD` | **17.15:1** | AAA |
| `text` on `surface` | `#0F1922` | `#FFFFFF` | **17.76:1** | AAA |
| `text-secondary` on `bg` | `#475569` | `#FAFBFD` | **7.32:1** | AAA |
| `text-muted` on `bg` | `#576574` | `#FAFBFD` | **5.76:1** | AA |
| `deep-cerulean` (`cerulean-text`) on `bg` | `#0369A1` | `#FAFBFD` | **5.73:1** | AA |
| `deep-cerulean` on `surface` | `#0369A1` | `#FFFFFF` | **5.93:1** | AA |
| `cerulean` (UI marks) on `bg` | `#0284C7` | `#FAFBFD` | **3.96:1** | 1.4.11 UI |
| `cerulean` (UI marks) on `surface` | `#0284C7` | `#FFFFFF` | **4.10:1** | 1.4.11 UI |
| `cyan-mid` (small-mark crest) on `bg` | `#0891B2` | `#FAFBFD` | **3.56:1** | 1.4.11 UI |
| `mineral-cyan` *(large crest tip highlight only)* | `#06B6D4` | `#FAFBFD` | **2.34:1** | Tip-only |
| `strata-deep` on `bg` | `#334155` | `#FAFBFD` | **10.00:1** | AAA |
| `strata-mid` on `bg` | `#475569` | `#FAFBFD` | **7.32:1** | AAA |
| `strata-edge` (fallback) on `bg` | `#64748B` | `#FAFBFD` | **4.60:1** | AA |
| `v0.8.1` pill text / bg | `#0369A1` | `#E0F2FE` | **5.17:1** | AA |
| `accent-contrast` on `cerulean-text` | `#FFFFFF` | `#0369A1` | **5.93:1** | AA |
| `teal` (UI marks) on `bg` | `#0D9488` | `#FAFBFD` | **3.62:1** | 1.4.11 UI |
| `teal-text` on `bg` | `#0F766E` | `#FAFBFD` | **5.29:1** | AA |

### Rising Spring Mark, Surface & Version Pill Tokens — Dark (`#0B1117` ground, `#131C26` surface)

| Token / Pairing | Foreground | Background | Measured Ratio | Level |
|---|---|---|---|---|
| `text` on `bg` | `#E8F0F6` | `#0B1117` | **16.47:1** | AAA |
| `text-secondary` on `bg` | `#9CB0C0` | `#0B1117` | **8.48:1** | AAA |
| `text-muted` on `bg` | `#7E93A6` | `#0B1117` | **5.97:1** | AA |
| `cerulean-base` on `bg` | `#0284C7` | `#0B1117` | **4.63:1** | AA |
| `cerulean` on `bg` | `#38BDF8` | `#0B1117` | **8.86:1** | AAA |
| `cerulean` on `surface` | `#38BDF8` | `#131C26` | **8.02:1** | AAA |
| `mineral-cyan` on `bg` | `#67E8F9` | `#0B1117` | **13.09:1** | AAA |
| `mineral-cyan` on `surface` | `#67E8F9` | `#131C26` | **11.86:1** | AAA |
| `strata-mid` on `bg` | `#94A3B8` | `#0B1117` | **7.40:1** | AAA |
| `strata-mid` on `surface` | `#94A3B8` | `#131C26` | **6.70:1** | AA |
| `strata-light` on `bg` | `#CBD5E1` | `#0B1117` | **12.78:1** | AAA |
| `strata-light` on `surface` | `#CBD5E1` | `#131C26` | **11.58:1** | AAA |
| `strata-fallback` on `bg` | `#64748B` | `#0B1117` | **3.99:1** | 1.4.11 UI |
| `v0.8.1` pill text / bg | `#7DD3FC` | `#0C2D42` | **8.57:1** | AAA |
| `accent-contrast` on `cerulean` | `#061926` | `#38BDF8` | **8.34:1** | AAA |

### Semantic Memory Tier Chips (`T0`–`T4`)

| Tier | Light (`fg` / `bg`) | Light Ratio | Dark (`fg` / `bg`) | Dark Ratio |
|---|---|---|---|---|
| **T0 Working** | `#334155` / `#EEF2F6` | **9.20:1** | `#CBD5E1` / `#1E293B` | **9.85:1** |
| **T1 Short-Term** | `#0369A1` / `#E0F2FE` | **5.17:1** | `#7DD3FC` / `#0C2D42` | **8.57:1** |
| **T2 Long-Term** | `#0F766E` / `#CCFBF1` | **4.86:1** | `#5EEAD4` / `#0C3331` | **9.26:1** |
| **T3 OKF 0.3 Canonical** | `#1D4ED8` / `#DBEAFE` | **5.49:1** | `#93C5FD` / `#172554` | **8.15:1** |
| **T4 Cold Archive (text)** | `#475569` / `#F1F5F9` | **6.92:1** | `#94A3B8` / `#18212B` | **6.34:1** |

*Note:* Keep T4 pill text at full `opacity: 1.0` (`6.92:1` light / `6.34:1` dark) and apply `opacity: 0.75` to the ghost dot only (`3.81:1` light on `#F1F5F9` / `4.17:1` dark on `#18212B`).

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

## 5. Arisoo Memory Observatory Visual Language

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

## 6. Typography, Spacing & Motion

- **Sans:** `-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", system-ui, sans-serif`
- **Mono:** `"SF Mono", ui-monospace, "JetBrains Mono", Menlo, monospace` (`tabular-nums` on counts, scores, TTLs, latencies, and timestamps)
- **Scale:** Display `48px/1.08/700`, H1 `28px/1.18/650`, H2 `18px/1.30/620`, Body `15px/1.55/400`, UI `13.5px/1.40/500`, Dense `12px/1.35/500` (tables/chips only), Code `12.5px/1.48/500`
- **Grid & Radii:** `4/8/12/16/24/32/48`, `44px` minimum touch target, `chip 6px`, `control 8px`, `card 12px`, `modal 16px`, `sheet 20px`, app-icon superellipse squircle `n=4.5` (`~10%` safe padding)
- **Motion:** `cubic-bezier(0.22, 1, 0.36, 1)`, micro `140ms`, sheet `240ms`, compositor-only (`transform`, `opacity`, `clip-path`)
