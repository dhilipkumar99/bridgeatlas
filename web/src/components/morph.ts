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
