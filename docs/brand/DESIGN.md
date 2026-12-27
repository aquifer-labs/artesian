---
name: Artesian Design System & Aquifer Labs Brand Identity
product: Artesian (Aquifer Labs)
sibling: Arisoo (v0.5.4)
version: "3.0.0"
status: Active (Spillway Profile Redesign)
mode: Operate / Read
platforms:
  - GitHub README & Docs (Light/Dark <picture> SVGs)
  - macOS / iOS / Web App Icons (Architectural superellipse squircle, RGBA)
  - Arisoo Memory Observatory Tab (Light/Dark semantic CSS tokens)
  - CLI / Gauge / Social & Launch Cards
contrast_floor: "WCAG 2.2 AA (>= 4.5:1 normal text, >= 3.0:1 large text & UI marks)"
---

<!-- SPDX-License-Identifier: Apache-2.0 -->

# Artesian Design System — Spillway Profile Edition (`v3.0.0`)

**Archetype & Surface Mode:** Swiss Brutalist Civil Engineering — **Operate** (Arisoo Memory Observatory, CLI gauge, node/edge inspectors) and **Read** (GitHub README, architecture specs, OKF 0.3 concept bundles). High-contrast matte limestone and basalt opaque surfaces, crisp hairline drafting grids, zero ornamental noise.

> **Visual anchor:** **Spillway Profile** — a mathematically constructed side-profile cross-section of a concrete dam spillway: horizontal reservoir head-deck, exact **Creager/USBR ogee crest** ($y - y_0 = a(x - x_0)^{1.85}$), steep concrete chute (`56°`), solid dam wedge footing resting dead flush along a horizontal datum line, and an **upturned circular flip-bucket ski-jump deflector lip** (`R = 11.6`, `38°` exit). A bold pressurized ribbon of **Alpine Glacial Cerulean-Teal** water enters horizontally, tracks the parabolic ogee across a crisp negative-space air gap, sweeps seamlessly through the bucket invert, and launches into a clean aerodynamic plume.

Replaces the retired `Rising Spring` (`v2.1.0`) purple/lavender-adjacent rounded glyph. **Zero violet, zero purple, zero indigo, zero lavender** anywhere in the mark, icons, banners, or CSS token system.

---

## 1. Aquifer Labs Sibling Brand Architecture

| Brand | Domain & Role | Silhouette / Mark | Dominant Hue | Secondary Signal | Surface Character |
|---|---|---|---|---|---|
| **Aquifer Labs** *(Parent Studio)* | Open-source local-first knowledge & data systems | Horizontal saturated aquifer band with 3 suspended droplets between caprock & bedrock, gentle surface seep above | Glacial Cerulean `#0B7FA0` | Specular Cyan `#1FAAC7` | Travertine limestone & slate |
| **Artesian** *(Memory Engine, `v0.8.5`)* | Boundary-isolated context governor & agent memory (`Rust 2024` / `OKF 0.3` / `GraphRAG` / `Qdrant`) | **Spillway Profile:** Concrete dam cross-section (head-deck + Creager ogee + steep chute + footing + upturned flip-bucket lip) paired with a separated pressurized water ribbon launching into an aerodynamic plume | **Alpine Glacial Cerulean-Teal** (`#0B7FA0 -> #1FAAC7` light / `#25B8D9 -> #6FE0F2` dark; `#096D8C` AA text) | **Matte Concrete** (`#2E3338` light / `#D4D8DC` dark) + chamfer bevel (`#474E56` / `#E8EBEE`) + anchor footing (`#1B1F23` / `#8A949E`) | **Warm Travertine-Limestone** (`#F6F5F1`) & **Deep Basalt-Slate** (`#111315`) |
| **Arisoo** *(Lakehouse & Observatory, `v0.5.4`)* | Native `Swift` DuckDB/DuckLake engine, LLM Wiki & read-only Memory Observatory | Continuous **Han River S-estuary curves** clipped inside a rounded square | **Royal Cobalt** (`#1D56B8 -> #0047A0`) | **Mineral Crimson** (`#CD2E3A` top-right crest) | Cool porcelain (`#FCFDFE` / `#EBF0F6`) |

### Strict Negative Constraints

- **No violet, purple, indigo, or lavender** anywhere in brand assets or `tokens.css`.
- No droplets, sparkles, gears, brains, neural meshes, magic wands, or boxy `"A"` glyphs.
- No zero-offset neon glows or muddy CGI surface noise.
- Maintain a deliberate negative-space channel between water ribbon and concrete spillway so the mark stays instantly recognizable at `16px`/`24px` **and** under CSS `filter: brightness(0) invert(1)` (used by the MkDocs hero).
- No Arisoo S-curve or crimson crest leakage into Artesian marks.

---

## 2. Canonical Geometry (`viewBox="0 0 64 64"`)

All vector marks, diagrams, OG cards, and `1024×1024` app icons derive deterministically from the same civil-engineering profile centered at `(32, 32)` (`x ∈ [9.40, 54.60]`, `y ∈ [14.50, 49.50]`, horizontal datum at `y = 49.50`, safe margin `14.7%` L/R and `22.7%` T/B):

1. **Upstream reservoir head-deck:** flat horizontal concrete sill feeding directly into the crest.
2. **Creager/USBR ogee crest:** $y = y_{\text{deck}} + a \cdot (x - x_{\text{crest}})^{1.85}$, matched tangentially to the `56°` chute slope.
3. **Steep straight chute & circular flip-bucket invert:** tangent circular arc (`R = 11.6`, exit deflection angle `38°`) terminating in an upturned concrete ski-jump deflector lip.
4. **Monolithic anchor footing:** heavy horizontal slab flush along datum `y = 49.50`.
5. **Separated pressurized water ribbon:** flat laminar upstream entry, parallel normal-offset flow down the ogee & chute, silk-smoothed free upper surface through the concave bucket (`R_top` kink-free), launching off the lip along a gentle parabolic ballistic plume tapering to a clean aerodynamic tip.

---

## 3. Asset Inventory & Honest Render Provenance (`docs/brand/`)

| File | Tier | Purpose |
|---|---|---|
| `artesian-icon-light.png` | Tier A | `1024×1024` 32-bit RGBA Warm Travertine superellipse (`n=4.5`, `r=424`) icon with hairline drafting grid, subtle matte stone grain (`feTurbulence`), formwork lift joints, and `(0,0,0,0)` outer corners |
| `artesian-icon-dark.png` | Tier A | `1024×1024` 32-bit RGBA Deep Basalt superellipse (`n=4.5`, `r=424`) icon with precast concrete elevation, luminous glacial cyan-teal ribbon, and `(0,0,0,0)` outer corners |
| `artesian-headgate-mark.svg` | Tier B | Canonical Spillway Profile `v3.0.0` responsive mark (`@media (prefers-color-scheme: dark)` shift; filename retained for existing doc/site links) |
| `artesian-mark.svg` | Tier B | Synced canonical Spillway Profile `v3.0.0` responsive mark |
| `artesian-mark-mono.svg` | Tier B | `currentColor` monochrome template (`1.0` water ribbon, `0.88` anchor footing, `0.58` concrete spillway mass) |
| `artesian-hero-light.svg` / `artesian-hero-dark.svg` | Tier B | GitHub README `<picture>` hero banners (`1200×280`, blueprint grid, faint elevation watermark, `v0.8.5` pill) |
| `artesian-badges.svg` / `artesian-badges-dark.svg` | Tier B | Compact status pill strip (`704×28`, `v0.8.5` pill) |
| `artesian-architecture.svg` / `artesian-architecture-dark.svg` | Tier B | Boundary-isolated 4-column architecture diagram (`1080×390`, Spillway Profile header mark, Hybrid Vector + GraphRAG, `v0.8.5`) |
| `aquifer-labs-family.svg` | Tier B | Sibling lockup: `Aquifer Labs` parent + `Artesian` Spillway Profile (`v0.8.5`) + `Arisoo` Han River S-estuary (`v0.5.4`) |
| `social-og-light.png` / `social-og-dark.png` | Tier A/B | `1200×630` Open Graph launch cards featuring Swiss editorial frame, version pill (rendered at `v0.8.2`), and right Spillway Profile elevation plate |
| `tokens.css` | Tokens | Canonical CSS custom properties (`:root`, `[data-theme="dark"]`, `prefers-color-scheme: dark`) — zero violet/purple/indigo/lavender |

> **Honest Render Provenance (`2026-12-25`):** `gemini-nano-banana-3` returned HTTP **`503 No capacity available`** on `2026-12-25`. Rather than blocking or shipping muddy fallback imagery, the entire **Spillway Profile `v3.0.0`** identity was crafted **deterministically as pure mathematical Swiss architectural SVG** (exact Creager `n=1.85` ogee curve, tangent chute, circular flip-bucket invert, ballistic plume) and rendered to crisp RGBA PNGs (`1024×1024` icons, `1200×630` OG cards, and a `16px/24px/32px/64px` legibility preview strip) via headless Google Chrome (`--default-background-color=00000000`, `--force-device-scale-factor=1`). Every PNG was verified with Pillow for exact dimensions, color mode, and strict `(0,0,0,0)` outer corners, and visually inspected at `16px`, `24px`, `32px`, `64px`, and full resolution.

---

## 4. Verified WCAG 2.2 Contrast Matrix (Python-Computed)

All ratios below were computed using the WCAG 2.2 relative luminance formula (`sRGB` linearization; alpha-composited where noted).

### Light Mode (`#F6F5F1` travertine ground, `#ECEAE3` surface)

| Token / Pairing | Foreground | Background | Ratio | Level |
|---|---|---|---|---|
| `text` / `bg` | `#181B1F` | `#F6F5F1` | **15.84:1** | AAA |
| `text` / `surface` | `#181B1F` | `#ECEAE3` | **14.35:1** | AAA |
| `text-secondary` / `bg` | `#434A52` | `#F6F5F1` | **8.23:1** | AAA |
| `text-muted` / `bg` | `#596068` | `#F6F5F1` | **5.84:1** | AA |
| `concrete` / `bg` | `#2E3338` | `#F6F5F1` | **11.69:1** | AAA |
| `concrete-bevel` / `bg` | `#474E56` | `#F6F5F1` | **7.72:1** | AAA |
| `concrete-foot` / `bg` | `#1B1F23` | `#F6F5F1` | **15.19:1** | AAA |
| `water-deep` (`cerulean-text`) / `bg` | `#096D8C` | `#F6F5F1` | **5.38:1** | AA |
| `water-start` (`cerulean` UI) / `bg` | `#0B7FA0` | `#F6F5F1` | **4.22:1** | 1.4.11 UI |
| `water-start` (`cerulean` UI) / `surface` | `#0B7FA0` | `#ECEAE3` | **3.83:1** | 1.4.11 UI |
| `water-end` *(tip highlight / large formats only)* | `#1FAAC7` | `#F6F5F1` | **2.52:1** | Tip-only |
| `v0.8.5` pill text / bg | `#075E78` | `#E1F1F5` | **6.28:1** | AA |
| `accent-contrast` / `water-deep` | `#FFFFFF` | `#096D8C` | **5.87:1** | AA |

### Dark Mode (`#111315` basalt ground, `#191D20` surface)

| Token / Pairing | Foreground | Background | Ratio | Level |
|---|---|---|---|---|
| `text` / `bg` | `#EEF1F3` | `#111315` | **16.41:1** | AAA |
| `text` / `surface` | `#EEF1F3` | `#191D20` | **14.95:1** | AAA |
| `text-secondary` / `bg` | `#ABB3BC` | `#111315` | **8.78:1** | AAA |
| `text-muted` / `bg` | `#8A949E` | `#111315` | **6.04:1** | AA |
| `concrete` / `bg` | `#D4D8DC` | `#111315` | **12.99:1** | AAA |
| `concrete-bevel` / `bg` | `#E8EBEE` | `#111315` | **15.56:1** | AAA |
| `concrete-foot` / `bg` | `#8A949E` | `#111315` | **6.04:1** | AA |
| `water-start` (`cerulean`) / `bg` | `#25B8D9` | `#111315` | **7.92:1** | AAA |
| `water-start` (`cerulean`) / `surface` | `#25B8D9` | `#191D20` | **7.22:1** | AAA |
| `water-end` / `bg` | `#6FE0F2` | `#111315` | **12.08:1** | AAA |
| `v0.8.5` pill text / bg | `#82E6F5` | `#0F2B34` | **10.31:1** | AAA |
| `accent-contrast` / `water-start` | `#082028` | `#25B8D9` | **7.16:1** | AAA |

### Semantic Memory Tier Chips (`T0`–`T4`)

| Tier | Light (`fg` / `bg`) | Light Ratio | Dark (`fg` / `bg`) | Dark Ratio |
|---|---|---|---|---|
| **T0 Working** | `#2E3338` / `#E9E7E0` | **10.31:1** | `#D4D8DC` / `#22272B` | **10.52:1** |
| **T1 Short-Term** | `#075E78` / `#E1F1F5` | **6.28:1** | `#82E6F5` / `#0F2B34` | **10.31:1** |
| **T2 Long-Term** | `#0B5D54` / `#DFF2EE` | **6.67:1** | `#74DEC9` / `#0E2B2A` | **9.33:1** |
| **T3 OKF 0.3 Canonical** | `#1A3A52` / `#DFE9F0` | **9.63:1** | `#A7CBE3` / `#162633` | **9.05:1** |
| **T4 Cold Archive (text)** | `#4A525A` / `#ECEAE3` | **6.59:1** | `#9AA3AC` / `#1B2024` | **6.42:1** |

*Note:* Keep T4 pill text at `opacity: 1.0` and apply `opacity: 0.75` to the ghost dot only (`3.72:1` light on `#ECEAE3` / `4.21:1` dark on `#1B2024`).

### Semantic OKF Trust, TTL & Governance Chips

| Chip | Light (`fg` / `bg`) | Light Ratio | Dark (`fg` / `bg`) | Dark Ratio |
|---|---|---|---|---|
| `human-reviewed` | `#1A5C38` / `#DCF0E4` | **6.70:1** | `#8CE0AE` / `#0E2A1B` | **9.80:1** |
| `machine-confirmed` | `#075E78` / `#E1F1F5` | **6.28:1** | `#82E6F5` / `#0F2B34` | **10.31:1** |
| `unverified` | `#7A4B08` / `#F7ECD4` | **6.31:1** | `#F4CE74` / `#2E2209` | **10.32:1** |
| `stale` | `#8A3B12` / `#F8E5D8` | **6.33:1** | `#F7B283` / `#311C0E` | **8.94:1** |
| `contradicts` | `#8F1D1D` / `#F9DFDF` | **7.05:1** | `#F6A0A0` / `#331415` | **8.35:1** |
| `immutable` *(iron-bronze)* | `#5C3D1E` / `#F0E6DA` | **7.96:1** | `#DEC09E` / `#2C2217` | **9.00:1** |

---

## 5. Arisoo Memory Observatory Visual Language

| Element | Shape & Stroke Grammar | Token |
|---|---|---|
| **T0 Working** | Dashed circle | `--at-tier-t0-*` |
| **T1 Short-Term** | Hollow ring + TTL countdown arc | `--at-tier-t1-*` |
| **T2 Long-Term** | Solid filled circle + bounded decay ring `[0.3×..1.5×]` | `--at-tier-t2-*` |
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
- **Grid & Radii:** `4/8/12/16/24/32/48`, `44px` minimum touch target, `chip 6px`, `control 8px`, `card 12px`, `modal 16px`, `sheet 20px`, app-icon superellipse squircle `n=4.5`
- **Motion:** `cubic-bezier(0.22, 1, 0.36, 1)`, micro `140ms`, sheet `240ms`, compositor-only (`transform`, `opacity`, `clip-path`)
