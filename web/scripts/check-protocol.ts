// The browser and the notebook must agree on request ids. Same pinned values as precompute/tests/test_request.py.
import { encodeRequest, requestId } from "../src/protocol.ts";

const cases: [string, string[], string][] = [
  ["whole_blood", ["STAT1"], "58d0efdbb8130bf1"],
  ["liver", ["APOB", "PCSK9", "LDLR"], "c4bfb1c030231013"],
  ["liver", ["LDLR", "APOB", "PCSK9", "LDLR"], "c4bfb1c030231013"],
];
let failed = 0;
for (const [ctx, genes, want] of cases) {
  const got = await requestId(ctx, genes);
  if (got !== want) { failed++; console.error(`requestId(${ctx}, ${genes}) = ${got}, expected ${want}`); }
}
const code = encodeRequest({ context: "liver", genes: ["APOB"], label: "Sjögren syndrome" });
const back = JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(code.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0))));
if (back.label !== "Sjögren syndrome" || /[+/=]/.test(code)) { failed++; console.error("encodeRequest round trip failed", code); }
console.log(failed ? `${failed} protocol check(s) FAILED` : "protocol OK: browser ids match the notebook's");
process.exit(failed ? 1 : 0);
