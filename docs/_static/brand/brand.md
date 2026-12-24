# HESurrogate — brand direction 01

Everything here is hand-authored vector geometry in this workspace. Every ratio below was
computed from the hex values actually present in the shipped SVGs (`check.py` re-derives
them from the files on each run), not chosen from a mood board.

Product facts: `hesurrogate==0.1.0.dev0`, MIT, CPython 3.11, `concrete-ml==1.9.0`
(`fhe="simulate"` for scoring), docs at <https://hesurrogate.readthedocs.io/en/latest/>,
React/Vite control plane in `webui/`. The sibling brand is `../sksurrogate/`.

## The one-line direction

**The plaintext search funnel crosses the FHE boundary and closes over the point.**

SKSurrogate's mark is a wireframe response surface: concentric ellipses and meridians
narrowing into a stem, with one warm point where the search lands. HESurrogate keeps that
construction — the same radius decay, the same ring and meridian counts, the same single
ember point — and changes exactly one thing: the throat does not end in a bare point. It
ends at the top edge of a **closed, chamfered block**, and the point sits **inside** it.

Read left to right, top to bottom: plaintext funnel → shared edge → sealed body. The
shared edge is the client/server boundary; the block is the compiled circuit. Nothing in
the mark is lettering, so it survives at favicon size and in one colour.

Why not the obvious alternative: a padlock says "security product", which is both the
current placeholder and the wrong claim — the point of the product is that the *search*
still happens in plaintext. The funnel is the honest half of the story, and the seal is
the other half. Keeping the funnel is also what makes the two repos read as one family
without redrawing SKSurrogate (which is frozen).

## Geometry (the whole mark, as parameters)

| Part | Value |
|---|---|
| viewBox | `0 0 128 128` (primary), `0 0 32 32` (favicon) |
| Funnel | top `y=17.7`, throat `y=87.7`, top radius `44`, throat radius `4.4` |
| Radius law | `r(t) = 4.4 + 41.6·(1−t)^2.1` — SKSurrogate's own decay exponent |
| Rings | 8 at `t = 0, .13, .26, .39, .52, .65, .78, .90`; `ry = 0.26·rx` |
| Meridians | 12 polylines at 30°, stroke 1.4, opacity 0.55 |
| Ring stroke | 2.1 |
| Seal | 34 × 34 block, top edge on the throat, chamfer 5.5, stroke 2.1, corner-join miter |
| Point | ember circle `r=3.8` at the seal's centre — the only warm mark |
| Gradient | vertical, `gradientUnits="userSpaceOnUse"`, `y1=17.7 y2=122.75` |

The seal is a **closed** path with a flat top edge; the throat's last ring lands on that
edge and stops. No port, no gap: the boundary is unbroken, which is the point.

## Two candidates, one shipped

`assets/exploration.html` / `exploration.png` carries both, at 24/48/128 px on both
grounds, plus a 6× nearest-neighbour zoom of the real 24 px raster.

- **A — sealed cell (shipped).** Chamfered 34 × 34 block. At 24 px the seal keeps four
  clean edges and the point sits isolated in the middle of a 6.375 px body.
- **B — lattice hexagon (not shipped).** The throat widens into a 40 × 18 flat-top
  hexagon. At 24 px the waist collapses onto the point — the dot touches the lower
  facets, and the silhouette loses the straight boundary that reads as a sealed body.

B is preserved as geometry in `make_sheets.py` so the comparison is reproducible; it
is not an asset anyone should ship.

## Palette, per ground

The mark ships in **three ramps** because one cannot serve both grounds. These are the same
four hues at three depths; no stop is a new hue, and there is no second gradient anywhere.

| Ramp | Used by | Stops | Ratio on `#ffffff` | on `#0f1115` / `#0d1117` |
|---|---|---|---|---|
| dark | `logo-dark.svg` | `#8AA5FF` `#5B7CFA` `#4FB3BF` `#E07A3C` | 2.36 / 3.68 / 2.46 / 2.99 | 8.01 / 5.14 / 7.68 / 6.32 (8.03 / 5.14 / 7.69 / 6.32) |
| light | `logo-light.svg` | `#2F49C8` `#2440B4` `#0E7C8A` `#B4521E` | 7.22 / 8.51 / 4.92 / 5.04 | — (2.62 / 2.22 / 3.84 / 3.75, unused) |
| dual | `mark.svg`, `favicon.svg` | `#5E84F0` `#4257D6` `#33929F` `#C05C25` | 3.48 / 5.89 / 3.65 / 4.38 | 5.43 / 3.21 / 5.18 / 4.32 (5.44 / 3.21 / 5.18 / 4.32) |

The dark ramp is SKSurrogate's shipped ramp, verbatim. It **fails** on white as line art —
`#8AA5FF` measures 2.36:1 and `#E07A3C` 2.99:1 — which is exactly why a light ramp exists
and why the standalone mark uses the dual ramp instead: worst stop 3.21:1 on `#0f1115`,
3.48:1 on white, both above the three-to-one floor for non-text graphics (WCAG 1.4.11).

Wordmark ink:

| Lockup | Ink | Measured |
|---|---|---|
| `logo-light.svg` | `#10151F` | **18.28 : 1** on `#ffffff` |
| `logo-dark.svg` | `#E6E9EE` | **15.53 : 1** on `#0f1115`, **15.55 : 1** on GitHub `#0d1117` |

A single ink cannot clear the 4.5 body-text gate on both grounds — a mid-grey that
passes white lands near four-to-one on `#0f1115`. Each lockup therefore carries the ink for its own ground, and
neither is shipped for the other. The mark itself contains no text; the ember point is a
fill, never a type colour.

## Typography

- **Wordmark:** Inter Display **Regular**, tracking `−0.018 em`, pair kerning read from the
  font's own GPOS `kern` feature (`ro −1.07`, `te −1.21`, `rr +0.34` at cap-100 units),
  converted to outlines by `tools/outline_text.py`. No live `<text>` in any SVG.
- **Provenance:** Inter Display, © 2016–2023 The Inter Project Authors, **SIL OFL 1.1**.
  Only the outlines of this one string are extracted; no font software is redistributed.
- **Lockup units:** cap height = 100. Mark ink height 176 (1.76 × cap), gap 58, mark ink
  centred on the cap band — not on the baseline, because the mark is taller than the caps.
- **Sheets only** (never the mark): Inter for body, Fira Mono for metadata at +0.12–0.16 em.

## Usage rules

- **Clear space:** 0.25 × mark width on all four sides. No rule, badge, second logo or
  caption inside it.
- **Minimum sizes:** mark 24 px; favicon 16 px; horizontal lockup 120 px wide. At 24 px the
  ember point measures ~1.4 px and lands as one blended warm pixel (measured `120,61,31` on
  `#0f1115`, `218,158,126` on white): the seal reads, the point is an accent rather than a
  disc. Below 24 px
  the mark's hairline collapses — use `favicon.svg`, which keeps three rings and six
  meridians and runs a 1.75-unit stroke on a 32-unit grid.
- **Optical correction:** inside the lockup the mark is drawn at **1.3 ×** stroke
  (ring 2.73, meridian 1.82). At the shipped 916.9-unit lockup displayed 300 px wide, the
  2.1-unit stroke lands at ~0.7 px and greys out; 1.3× holds it. Measured mark share of the
  lockup's ink: 0.112 with the Medium wordmark and no boost, 0.134 with the Regular wordmark
  and the 1.3× boost — the boost is what stops the mark reading as a watermark. Geometry,
  ring count and ring:meridian ratio are unchanged; the favicon applies the same idea.
- **Grounds:** `#0f1115` (app, GitHub dark, this folder) and `#ffffff` (RTD default,
  print). The mark reads on both; the lockups do not travel across grounds.
- **One warm mark:** exactly one ember element per view. It is the converged point; it is
  not a bullet, a status colour or a highlight.

## What is excluded

- No padlock silhouette (the current `webui/public/favicon.svg` placeholder is retired by
  this kit), no shield-with-key, no literal "FHE" lettering in the mark.
- No second gradient, no drop shadow, no blur, no `<filter>`, no raster inside any SVG.
- No text in `mark.svg` / `mark-mono.svg` / `favicon.svg`.
- No generated raster is the mark. No image model was used anywhere in this kit: the
  sheets are HTML rendered by Chrome, the SVGs are Python string geometry, the wordmark is
  font outlines. There is no model licence to clear because there is no model.

## Files

| File | What |
|---|---|
| `assets/mark.svg` | primary mark, dual-ground ramp, 128 × 128 |
| `assets/mark-mono.svg` | identical geometry, `currentColor` only |
| `assets/logo-light.svg` | lockup on white (`#10151F` ink), viewBox `0 -138 916.9 176` |
| `assets/logo-dark.svg` | lockup on `#0f1115` / `#0d1117` (`#E6E9EE` ink) |
| `assets/favicon.svg` | simplified mark, 32 × 32 |
| `assets/social-preview.png` | 1280 × 640, 190 369 bytes |
| `assets/exploration.png` / `.html` | 1600 × 1024 candidate sheet + its source |
| `assets/brand-sheet.png` / `.html` | 1600 × 1024 system sheet + its source |
| `assets/wordmark.json` | outlined wordmark (path data, per-glyph advances, kerning) |
| `make_mark.py` | stdlib-only generator for the five SVGs |
| `make_sheets.py` | venv runner: the three HTML sheets + Chrome screenshots |
| `tools/outline_text.py` | one-off: Inter Display → outlines (needs fontTools) |
| `check.py` | stdlib verification + `manifest.json` builder |
| `manifest.json` | hashes, bytes, generator, licence, measured ratios |

Regenerate:

```bash
cd /home/mehdi/Code/Atelier/designs/hesurrogate
env -u PYTHONPATH /home/mehdi/Code/Atelier/.venv/bin/python make_mark.py      # 5 SVGs
env -u PYTHONPATH /home/mehdi/Code/Atelier/.venv/bin/python make_sheets.py    # 3 PNGs + 3 HTML
env -u PYTHONPATH /home/mehdi/Code/Atelier/.venv/bin/python check.py --manifest && \
env -u PYTHONPATH /home/mehdi/Code/Atelier/.venv/bin/python check.py         # verify
```

Licence: **MIT**, matching HESurrogate. Inter Display is OFL 1.1 and is not redistributed —
only one string's outlines, embedded as paths.
