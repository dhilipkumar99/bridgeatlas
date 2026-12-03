import "./style.css";
import { h, replace } from "./dom";
import { searchBox } from "./components/search";
import { failure } from "./components/panel";
import { homeView } from "./views/home";
import { geneView } from "./views/gene";
import { diseaseView } from "./views/disease";
import { aboutView } from "./views/about";

const app = document.getElementById("app")!;
const main = h("main", { id: "main", tabindex: "-1" });
const headerSearch = h("div", { class: "header-search" }, searchBox());

const themeBtn = h("button", { type: "button", class: "theme", "aria-label": "Toggle dark mode" }, "◐");
themeBtn.addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "light" : "dark";
  localStorage.setItem("theme", document.documentElement.dataset.theme);
});
const saved = localStorage.getItem("theme");
if (saved) document.documentElement.dataset.theme = saved;

replace(app,
  h("a", { class: "skip", href: "#main", onclick: (e: Event) => { e.preventDefault(); main.focus(); } }, "Skip to content"),
  h("header", { class: "top" },
    h("a", { href: "#/", class: "brand" }, h("span", { class: "mark" }, "◆"), "BridgeAtlas"),
    headerSearch,
    h("nav", null, h("a", { href: "#/about" }, "Methods"), themeBtn)),
  main,
  h("footer", null,
    h("p", null, "Research use only. Model outputs are hypotheses, not clinical or causal claims. ",
      "Independent open-source project; not affiliated with NASA. Model: NASA BridgeRNA (Apache-2.0). ",
      h("a", { href: "#/about" }, "Methods, provenance and credits"), ".")));

async function route() {
  const hash = location.hash.replace(/^#/, "") || "/";
  const [, kind, ...rest] = hash.split("/");
  const arg = decodeURIComponent(rest.join("/"));
  headerSearch.hidden = !kind;
  window.scrollTo(0, 0);
  try {
    if (!kind) homeView(main);
    else if (kind === "gene" && arg) await geneView(main, arg);
    else if (kind === "disease" && arg) await diseaseView(main, arg);
    else if (kind === "about") aboutView(main);
    else (document.title = "Not found · BridgeAtlas", replace(main, h("div", { class: "empty" }, h("h1", null, "Not found"), h("p", null, h("a", { href: "#/" }, "Back to search")))));
  } catch (e) {
    replace(main, failure(e));
  }
}

window.addEventListener("hashchange", route);
route();
