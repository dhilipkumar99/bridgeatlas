# Morph card

A section card that starts as a **preview** (the top third of the section), lets its **edges flow** when hovered, and **expands into the full section** when clicked. Every result panel on BridgeAtlas (gene and disease pages) is one.

| State | What you see | How it's triggered |
|---|---|---|
| Preview | Header (title, provenance badge, ＋ button) above a window onto the top third of the section, faded at the bottom | default |
| Hover | A light flows around the card edge, the card lifts 2 px, the bottom fade ripples, and a "Click to expand" pill appears | pointer over a collapsed card, or keyboard focus inside it |
| Expanded | The card spans the full row and shows the whole section; ＋ turns into − | click anywhere on the card, or Enter/Space on ＋ |
| Collapse | Back to the preview in its grid cell | − button, or Escape while focus is inside |

Files:
- [`web/src/components/morph.ts`](../web/src/components/morph.ts): behavior
- [`web/src/style.css`](../web/src/style.css): the "result grid" and "morph card" blocks
- [`web/src/components/panel.ts`](../web/src/components/panel.ts): where every panel becomes a morph card

No dependencies and no animation assets: everything is CSS plus the Web Animations API.

---

## 1. Design decisions

1. **Height comes from the content.** The preview is `clamp(170px, contentHeight / 3, 340px)`, measured live with a `ResizeObserver`. Panels that load asynchronously, switch tissue, or render a result later keep a correct preview without any caller code. Panels shorter than the minimum show whole (`mc-short`): no fade, no hint, since nothing is hidden.
2. **FLIP for the expansion, not height transitions.** Changing `grid-column` and `height: auto` can't be transitioned in CSS. The card records where every grid cell is (**F**irst), switches state so the layout jumps to its final arrangement (**L**ast), **I**nverts each element with a transform/size back to where it was, and **P**lays to zero. The expanding card animates its own size and position; its neighbours slide to their new cells.
3. **`grid-auto-flow: dense`.** When a card in the right column expands to a full row, the next card backfills the hole instead of leaving a gap. Neighbours animate into place, so the reorder is visible rather than jarring.
4. **The content reflows once, hidden by a fade.** Expanding changes the content width from one column to two, so the content re-lays out in the first frame. A 0.25 → 1 opacity fade over the first 70 % of the motion hides the jump.
   - An earlier version laid the content out at full width and showed only the *central* top third, so nothing would reflow. It cut the first and last characters off every row (gene symbols, tissue names), so the readable preview won.
5. **Hidden content is inert.** While collapsed, the content below the fade is `inert`: it can't be tabbed into, clicked or read out by screen readers. The first click anywhere on a collapsed card therefore always means "expand". It never follows a link you could only half see.
6. **Interrupt-safe.** Each toggle cancels any running morph animations before measuring. Rapid clicks never measure a mid-flight position or leave a stuck `mc-animating` class; the final state always matches the last click.
7. **Registered custom properties for the hover motion.** `@property` makes `--mc-angle` (the flowing edge light) and `--mc-fade-b` (the rippling bottom fade) animatable. The effect is pure CSS on the compositor, with no JS on hover.
8. **Respects the user.**
   - `prefers-reduced-motion`: no lift, no flow, no ripple, and instant state changes. The accent edge still shows on hover, as a static cue.
   - `@media print`: every card prints fully expanded.
   - Below 760 px the grid has one column.

## 2. Usage

Any element created by `panel(...)` is a morph card. To place cards two per row, put them (or the async slots that will hold them) in a `.panel-grid`:

```ts
h("div", { class: "panel-grid" },
  async(payload, (p) => neighborsPanel(p), "Loading neighbors"),   // async wrappers are fine: the grid cell is found by walking up
  computePanel({ ... }),
)
```

To make any other element a morph card, see `panel()` below: build the card with its header, then call `morph(card, header, inner, title)`.

---

## 3. Annotated source: `panel.ts` (integration)

```ts
export function panel(opts: {
  title: string;
  provenance: Provenance;
  source: string;
  about?: Node | string;
  body: Node;
  id?: string;
}): HTMLElement {
  const about = opts.about
    ? h("details", { class: "about" }, h("summary", null, "How to read this"), h("div", null, opts.about))
    : null;
  const header = h("header", null,
    h("h2", null, opts.title),
    h("span", { class: `badge ${opts.provenance}`, title: opts.source },
      opts.provenance === "model" ? "Model-derived" : "Curated", h("span", { class: "src" }, ` · ${opts.source}`)));
  const card = h("section", { class: `panel ${opts.provenance}`, id: opts.id }, header);
  morph(card, header, h("div", null, about, opts.body), opts.title);
  return card;
}
```

- `about` and `body` go together into `inner`, the part that is previewed. The header (title and provenance badge) always stays fully visible, so a collapsed card still says what it is and whether it is model-derived or curated.
- `morph()` appends the window and the hint to `card` itself, so callers keep returning `card` as before.

## 4. Annotated source: `morph.ts` (behavior)

```ts
// Morph card: a panel that starts as a preview of the central top third of itself, ripples at its edges on hover,
// and expands into the full section on click. Documented in docs/morph-card.md.
//
// The preview is the top third of the section as it lays out in its card, faded at the bottom edge. On open, the
// card FLIPs (First, Last, Invert, Play) from its cell to a full-width row while its neighbours slide out of the
// way; the content reflows once at the start, hidden by a short fade, so nothing is ever cropped from the sides.

import { h } from "../dom";

const DURATION = 480;
const EASE = "cubic-bezier(.2, .8, .2, 1)";
const PREVIEW_MIN = 170;
const PREVIEW_MAX = 340;
const GRID = "panel-grid";

const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

/** The grid cell that holds `card`: the card itself or an async wrapper whose parent is the grid. */
function gridItem(card: HTMLElement): HTMLElement | null {
  let el: HTMLElement = card;
  while (el.parentElement && !el.parentElement.classList.contains(GRID)) el = el.parentElement;
  return el.parentElement ? el : null;
}

/**
 * Turn `card` (which already contains its `header`) into a morph card: `inner` (everything below the header) is
 * appended inside a preview window. Works before or after the card is in the document.
 */
export function morph(card: HTMLElement, header: HTMLElement, inner: HTMLElement, title: string): void {
  inner.classList.add("mc-inner");
  const win = h("div", { class: "mc-window" }, inner);
  const toggle = h("button", { type: "button", class: "mc-toggle", "aria-expanded": "false", "aria-label": `Expand ${title}` },
    h("span", { class: "mc-icon", "aria-hidden": "true" }));
  const hint = h("span", { class: "mc-hint", "aria-hidden": "true" }, "Click to expand");
  header.append(toggle);
  card.classList.add("mc");
  card.append(win, hint);
  inner.inert = true; // hidden content is neither focusable nor clickable while collapsed

  let open = false;

  // ------------------------------------------------------------------ measuring
  // --mc-preview-h: a third of the content's height, clamped so tiny and huge panels both preview well.
  const measure = () => {
    const third = inner.offsetHeight / 3;
    card.style.setProperty("--mc-preview-h", `${Math.round(Math.min(PREVIEW_MAX, Math.max(PREVIEW_MIN, third)))}px`);
    card.classList.toggle("mc-short", inner.offsetHeight <= PREVIEW_MIN + 8); // nothing hidden: no fade, no hint
  };
  let frame = 0;
  const ro = new ResizeObserver(() => { cancelAnimationFrame(frame); frame = requestAnimationFrame(measure); });
  ro.observe(inner);
  ro.observe(card);

  // ------------------------------------------------------------------ open / close (FLIP)
  function setOpen(next: boolean) {
    if (next === open) return;
    const item = gridItem(card);
    const cells = item?.parentElement ? [...item.parentElement.children] as HTMLElement[] : [];
    // First: where everything is now. Running animations are settled first so they are not measured mid-flight.
    for (const el of [card, inner, ...cells]) el.getAnimations().forEach((a) => a.cancel());
    const before = new Map(cells.map((el) => [el, el.getBoundingClientRect()]));
    const cardA = card.getBoundingClientRect();
    const innerA = inner.getBoundingClientRect();

    // Change state. Layout jumps to the final arrangement instantly...
    open = next;
    card.classList.toggle("mc-open", open);
    item?.classList.toggle("mc-span", open);
    inner.inert = !open;
    toggle.setAttribute("aria-expanded", String(open));
    toggle.setAttribute("aria-label", `${open ? "Collapse" : "Expand"} ${title}`);
    measure();

    // ...then each element is animated back from where it was (Last, Invert, Play).
    const cardB = card.getBoundingClientRect();
    const innerB = inner.getBoundingClientRect();
    if (reducedMotion()) return afterMorph();
    const opts: KeyframeAnimationOptions = { duration: DURATION, easing: EASE };
    card.classList.add("mc-animating");
    const anim = card.animate([
      { width: `${cardA.width}px`, height: `${cardA.height}px`, transform: `translate(${cardA.left - cardB.left}px, ${cardA.top - cardB.top}px)` },
      { width: `${cardB.width}px`, height: `${cardB.height}px`, transform: "none" },
    ], opts);
    // The content reflows to its new width in the first frame; a brief fade hides the jump.
    const dy = (innerA.top - cardA.top) - (innerB.top - cardB.top);
    inner.animate([{ opacity: 0.25, transform: `translateY(${dy}px)` }, { opacity: 1, transform: "none" }],
      { duration: DURATION * 0.7, easing: "ease-out" });
    // Neighbours slide to their new cells instead of jumping.
    for (const el of cells) {
      if (el === item) continue;
      const a = before.get(el)!, b = el.getBoundingClientRect();
      if (a.left !== b.left || a.top !== b.top) {
        el.animate([{ transform: `translate(${a.left - b.left}px, ${a.top - b.top}px)` }, { transform: "none" }], opts);
      }
    }
    anim.finished.then(afterMorph, () => { /* superseded by a newer toggle */ });
  }

  function afterMorph() {
    card.classList.remove("mc-animating");
    if (!open) return;
    const r = card.getBoundingClientRect();
    if (r.top < 64 || r.top > innerHeight * 0.6) {
      card.scrollIntoView({ block: "start", behavior: reducedMotion() ? "auto" : "smooth" });
    }
  }

  // ------------------------------------------------------------------ input
  card.addEventListener("click", (e) => {
    if (open || (e.target as Element).closest(".mc-toggle")) return;
    setOpen(true);
    toggle.focus({ preventScroll: true });
  });
  toggle.addEventListener("click", () => setOpen(!open));
  card.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && open) { setOpen(false); toggle.focus({ preventScroll: true }); }
  });

}
```

Notes, top to bottom:

- **Constants:**
  - `DURATION` 480 ms with `cubic-bezier(.2,.8,.2,1)`: a fast start and a long settle, so large moves don't feel sluggish.
  - `PREVIEW_MIN`/`PREVIEW_MAX` bound the preview so tiny panels don't look empty and long tables don't dominate the grid.
- **`gridItem()`:** panels are often wrapped in async placeholders (`.slot`), so the element that occupies a grid cell is not always the card. Walking up to the child of `.panel-grid` puts `mc-span` on the right element.
- **Setup:**
  - The toggle is a real `<button>` with `aria-expanded` and an `aria-label` that names the panel ("Expand Model-implied neighbors").
  - The hint pill is `aria-hidden`: it duplicates the button for pointer users.
- **`measure()`:**
  - Runs from a `ResizeObserver` on the content and the card, batched to one call per animation frame, so a burst of resizes costs one layout read.
  - It only writes a CSS variable and two classes, so it can't loop: the preview height doesn't change the content height it measures.
- **`setOpen()`, the FLIP sequence:**
  1. Cancel running morph animations so measurements are of real positions.
  2. Record the rect of every grid cell, the card and the content (**First**).
  3. Toggle state: `mc-open` on the card, `mc-span` on its grid cell, `inert`, `aria-expanded`, the label. Then re-measure.
  4. Read the new rects (**Last**).
  5. Animate:
     - the card from its old size and offset to its new ones (**Invert + Play**);
     - the content with a short fade and a vertical offset;
     - each moved neighbour by translate only.
  6. Under reduced motion, steps 4–5 are skipped: the state change is instant.
- **`afterMorph()`:** when a card opens far from the top of the viewport (or partly above it), it scrolls to the card's start so the expanded section is read from its beginning.
- **Input:**
  - A click anywhere on a collapsed card opens it; clicks inside an open card (selects, links, buttons) are left alone.
  - Focus moves to the toggle, so Enter, Space or Escape work immediately.
  - Escape collapses the card from anywhere inside it.

## 5. Annotated source: CSS

### Grid

```css
/* ---------- result grid: two sections per row */
.panel-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-auto-flow: row dense; gap: 1rem; align-items: start; }
.panel-grid > .mc-span { grid-column: 1 / -1; }
.panel-grid > .slot:has(> span:only-child:empty) { display: none; } /* panels that resolved to nothing */
.panel-grid .panel { margin-bottom: 0; }
@media (max-width: 760px) { .panel-grid { grid-template-columns: minmax(0, 1fr); } }
```

- `minmax(0, 1fr)` instead of `1fr` stops wide tables from forcing a column wider than half the page.
- `align-items: start` keeps each preview at its own height rather than stretching it to its row neighbour.
- The `:has()` rule hides async slots that resolved to nothing (for example, a gene with no drugs), so they don't leave holes.

### Card

```css
/* ---------- morph card (docs/morph-card.md) */
@property --mc-angle { syntax: "<angle>"; inherits: false; initial-value: 0deg; }
@property --mc-fade-b { syntax: "<length>"; inherits: true; initial-value: 0px; }

.mc { --mc-accent: var(--model); position: relative; isolation: isolate; cursor: pointer;
  transition: box-shadow .25s ease, translate .25s ease; }
.mc.curated { --mc-accent: var(--curated); }
.mc > header { position: relative; z-index: 2; display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: start; gap: .35rem .75rem; }
.mc > header h2 { grid-column: 1; grid-row: 1; align-self: center; }
.mc > header .badge { grid-column: 1; grid-row: 2; justify-self: start; overflow: hidden; text-overflow: ellipsis; max-width: 100%; }
.mc > header .mc-toggle { grid-column: 2; grid-row: 1 / span 2; }
.mc-window { position: relative; overflow: hidden; height: var(--mc-preview-h, 220px); --mc-fade-b: 56px;
  transition: --mc-fade-b .45s ease;
  -webkit-mask-image: linear-gradient(to bottom, #000 calc(100% - var(--mc-fade-b)), transparent);
  mask-image: linear-gradient(to bottom, #000 calc(100% - var(--mc-fade-b)), transparent); }
.mc.mc-short:not(.mc-open) .mc-window { height: auto; --mc-fade-b: 0px; }

/* hover: a light flows around the edge and the bottom fade ripples, hinting there is more */
.mc::before { content: ""; position: absolute; inset: -1px; border-radius: inherit; padding: 1.5px; z-index: 3; pointer-events: none;
  background: conic-gradient(from var(--mc-angle), transparent 0 50%, color-mix(in srgb, var(--mc-accent) 35%, transparent) 65%, var(--mc-accent) 80%, transparent 95%);
  -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0); -webkit-mask-composite: xor;
  mask: linear-gradient(#000 0 0) content-box exclude, linear-gradient(#000 0 0);
  opacity: 0; transition: opacity .3s ease; }
.mc-hint { position: absolute; left: 50%; bottom: .55rem; translate: -50% 4px; z-index: 2; font-size: .75rem; font-weight: 600;
  color: var(--mc-accent); background: var(--surface-1); border: 1px solid color-mix(in srgb, var(--mc-accent) 40%, var(--border));
  border-radius: 999px; padding: .1rem .7rem; opacity: 0; pointer-events: none; transition: opacity .25s ease, translate .25s ease; }
.mc:not(.mc-open):hover { box-shadow: 0 10px 30px -14px color-mix(in srgb, var(--mc-accent) 55%, transparent); translate: 0 -2px; }
.mc:not(.mc-open):hover::before { opacity: 1; animation: mc-flow 2.6s linear infinite; }
.mc:not(.mc-open):hover .mc-window { animation: mc-ripple 1.8s ease-in-out infinite alternate; }
.mc:not(.mc-open):not(.mc-short):hover .mc-hint, .mc:not(.mc-open):focus-within .mc-hint { opacity: 1; translate: -50% 0; }
@keyframes mc-flow { to { --mc-angle: 360deg; } }
@keyframes mc-ripple { from { --mc-fade-b: 56px; } to { --mc-fade-b: 96px; } }

/* expanded: the window is the whole section */
.mc.mc-open { cursor: auto; }
.mc.mc-open .mc-window { height: auto; overflow: visible; --mc-fade-b: 0px; -webkit-mask-image: none; mask-image: none; }
.mc.mc-animating { overflow: hidden; z-index: 5; }
.mc.mc-animating .mc-window { overflow: hidden; }

/* toggle: a plus that turns into a minus */
.mc-toggle { position: relative; width: 1.9rem; height: 1.9rem; flex: none; border-radius: 999px; cursor: pointer;
  border: 1px solid var(--border); background: var(--surface-1); color: var(--mc-accent); }
.mc-toggle:hover { background: var(--surface-2); }
.mc-icon, .mc-icon::after { position: absolute; left: 50%; top: 50%; width: .8rem; height: 2px; margin: -1px 0 0 -.4rem; border-radius: 2px; background: currentColor; }
.mc-icon::after { content: ""; left: 0; top: 0; margin: 0; rotate: 90deg; transition: rotate .35s ease; }
.mc.mc-open .mc-icon::after { rotate: 0deg; }

@media (prefers-reduced-motion: reduce) {
  .mc, .mc-window, .mc-hint, .mc::before, .mc-icon::after { transition: none; }
  .mc:not(.mc-open):hover { translate: none; }
  .mc:not(.mc-open):hover::before, .mc:not(.mc-open):hover .mc-window { animation: none; }
  .mc:not(.mc-open):hover::before { opacity: 1; }
}
@media print {
  .panel-grid { display: block; }
  .mc .mc-window { height: auto !important; -webkit-mask-image: none; mask-image: none; }
  .mc-toggle, .mc-hint, .mc::before { display: none; }
}
```

- **`@property` registrations:** without them, `--mc-angle` and `--mc-fade-b` would jump instead of animating.
- **`.mc-window`:** the preview window.
  - Its height is the measured `--mc-preview-h`.
  - The bottom fade is a mask (`--mc-fade-b`, 56 px), not an overlay, so it works on any background and in both themes.
- **`.mc::before`:** the flowing edge.
  - A conic gradient rotated by `--mc-angle` in the card's accent colour: purple for model-derived, green for curated.
  - It's masked down to a 1.5 px ring with the content-box/border-box mask trick, so it never covers the content.
- **Hover:**
  - `mc-flow` turns the light around the edge every 2.6 s.
  - `mc-ripple` breathes the bottom fade between 56 and 96 px, like the hidden content pushing at the edge.
  - The hint pill rises into view.
- **`.mc.mc-open`:** removes the mask and height limit, and switches the cursor back to normal for the now-interactive content.
- **`.mc.mc-animating`:** clips the content to the animating box and raises the card above its neighbours while it moves.
- **Toggle:** two bars; the vertical one rotates flat when open (＋ → −).
- **Reduced motion and print:** see design decision 8.

## 6. Verified behavior

Checked in Chrome on the STAT1 gene page and the lupus disease page:

- Seven panels lay out two per row, each preview a third of its section's height (170–340 px).
- On hover, the edge light, lift, bottom ripple and "Click to expand" pill all appear.
- Clicking the first card expanded it to the full row (495 → 1005 px). The next cards backfilled and slid into place, the toggle received focus, and `aria-expanded` read `true`.
- Escape collapsed it back to its cell.
- Three clicks 90–120 ms apart, mid-animation, ended open (an odd count) at full width. No morph animation or `mc-animating` class was left behind.
- The content of collapsed cards stays `inert`.

## 7. Tuning

| Want | Change |
|---|---|
| Taller/shorter previews | `PREVIEW_MIN`, `PREVIEW_MAX`, or the `/ 3` in `measure()` |
| Faster/slower morph | `DURATION`, `EASE` |
| Calmer hover | the `mc-flow` duration (2.6 s) or remove `mc-ripple` |
| One column everywhere | `grid-template-columns: minmax(0, 1fr)` on `.panel-grid` |
| Start a card expanded | call its toggle once after creating it, or add `mc-open` and `mc-span` and set `inner.inert = false` |
