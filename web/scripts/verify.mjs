// Does the browser library count tokens exactly like the Python measurements?
// Compares FLORES-200 totals with results/results.json for every model in the demo.
// Usage: npm run verify   (needs data/raw/flores200_dataset.tar.gz)
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { hubUrl, loadTokenizer, split } from "../src/tokenizer.js";

const root = new URL("../../", import.meta.url).pathname;
const json = (path) => JSON.parse(readFileSync(root + path, "utf8"));
const models = json("web/src/models.json");
const expected = new Map(json("results/results.json").tokenizers.map((t) => [t.tokenizer, t]));

const lines = (lang) =>
  execFileSync("tar", ["-xzOf", root + "data/raw/flores200_dataset.tar.gz",
    `./flores200_dataset/devtest/${lang}.devtest`], { encoding: "utf8" }).trimEnd().split("\n");
const texts = { tr: lines("tur_Latn"), en: lines("eng_Latn") };

const getJson = (repo) => async (file) => {
  if (!repo) return json("web/public/tokenizers/berturk/" + file);
  const res = await fetch(hubUrl(repo, file));
  if (!res.ok) throw new Error(`${repo}/${file}: HTTP ${res.status}`);
  return res.json();
};

const results = await Promise.all(models.map(async (model) => {
  const loaded = await loadTokenizer(model, getJson(model.repo));
  const { tokenizer } = loaded;
  const total = (list) => list.reduce(
    (n, text) => n + tokenizer.encode(text, { add_special_tokens: false }).ids.length, 0);
  const got = { tr: total(texts.tr), en: total(texts.en) };
  const want = expected.get(model.name);
  const ok = got.tr === want.tr_tokens && got.en === want.en_tokens;
  console.log(`${ok ? "OK  " : "FAIL"} ${model.name.padEnd(13)} tr ${got.tr}/${want.tr_tokens}  en ${got.en}/${want.en_tokens}`);
  if (!ok || process.argv.includes("-v"))
    console.log("     ", split(loaded, model.kind, "Evlerimizden Ayşe'ye — 🙂").map((p) => p.text).join("|"));
  return ok;
}));
process.exit(results.every(Boolean) ? 0 : 1);
