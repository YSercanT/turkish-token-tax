import "./style.css";
import results from "../../results/results.json";
import models from "./models.json";
import { hubUrl, loadTokenizer, split, type Loaded, type Model, type Piece } from "./tokenizer.js";

// Add your own examples here.
const EXAMPLES = [
  { label: "Turkish", text: "Yarın arkadaşlarımla sinemaya gideceğim." },
  { label: "Same sentence in English", text: "I will go to the cinema with my friends tomorrow." },
  { label: "One very long word", text: "Çekoslovakyalılaştıramadıklarımızdan mısınız?" },
];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const input = $<HTMLTextAreaElement>("text");
const addButton = $<HTMLButtonElement>("add");

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = text;
  return node;
}

// Downloaded files are kept in the browser, so the next visit does not fetch them again.
async function getFile(model: Model, file: string) {
  if (!model.repo) return (await fetchOk(`./tokenizers/berturk/${file}`)).json();
  const url = hubUrl(model.repo, file);
  const cache = await globalThis.caches?.open("tokenizers").catch(() => undefined);
  const saved = await cache?.match(url);
  if (saved) return saved.json();
  const res = await fetchOk(url);
  cache?.put(url, res.clone()).catch(() => {}); // storage may be full; the page still works
  return res.json();
}

async function fetchOk(url: string) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res;
}

// Each tokenizer is prepared once per visit; a failed download may be tried again.
const downloads = new Map<string, Promise<Loaded>>();
function download(model: Model): Promise<Loaded> {
  let pending = downloads.get(model.name);
  if (!pending) {
    pending = loadTokenizer(model, (file) => getFile(model, file));
    pending.catch(() => downloads.delete(model.name));
    downloads.set(model.name, pending);
  }
  return pending;
}

/** Coloured pieces, each with the number (token ID) the model receives. */
function pieceList(pieces: Piece[]) {
  const list = el("div", "pieces");
  pieces.forEach(({ text, id, note }, i) => {
    const piece = el("span", `piece c${i % 4}${note ? " odd" : ""}`);
    if (note) piece.title = note;
    piece.append(
      el("span", "", text.replaceAll(" ", "\u00a0").replaceAll("\n", "↵")),
      el("span", "id", String(id)),
    );
    list.append(piece);
    if (text.includes("\n")) list.append(el("br"));
  });
  return list;
}

/** One model choice with its result underneath. */
class Slot {
  readonly root = el("section", "slot");
  private readonly select = el("select");
  private readonly status = el("p", "status");
  private readonly output = el("div", "output");
  private loaded: Loaded | null = null;
  private request = 0;
  private timer = 0;
  model: Model | null = null;

  constructor(label: string, onRemove?: () => void) {
    this.select.setAttribute("aria-label", label);
    this.select.append(new Option(label, ""));
    models.forEach((m, i) => this.select.append(new Option(`${m.name} (${m.mb} MB)`, String(i))));
    this.select.onchange = () => {
      // Short wait, so stepping through the list with arrow keys does not download every model.
      clearTimeout(this.timer);
      this.timer = window.setTimeout(() => this.choose(this.select.value), 300);
    };
    this.status.setAttribute("role", "status");

    const controls = el("div", "controls");
    controls.append(this.select);
    if (onRemove) {
      const remove = el("button", "link", "Remove");
      remove.type = "button";
      remove.onclick = onRemove;
      controls.append(remove);
    }
    this.root.append(controls, this.status, this.output);
  }

  focus() {
    this.select.focus();
  }

  /** Load the model at this position in models.json. */
  choose(index: string) {
    this.select.value = index;
    if (index !== "") this.load(models[Number(index)]);
  }

  private async load(model: Model) {
    const request = ++this.request;
    this.model = this.loaded = null;
    this.status.textContent = `Loading ${model.name} (${model.mb} MB)…`;
    refresh();
    try {
      const loaded = await download(model);
      if (request !== this.request) return; // another model was chosen meanwhile
      this.loaded = loaded;
      this.model = model;
      this.status.textContent = "";
    } catch {
      if (request !== this.request) return;
      const retry = el("button", "link", "Try again");
      retry.type = "button";
      retry.onclick = () => this.load(model);
      this.status.replaceChildren(`${model.name} could not be loaded. Check your connection. `, retry);
    }
    refresh();
  }

  render(text: string) {
    this.output.replaceChildren();
    if (!this.model || !this.loaded) return;
    if (!text.trim()) {
      this.output.append(el("p", "aside", "Write something above to see its tokens."));
      return;
    }
    const { name, kind } = this.model;
    const pieces = split(this.loaded, kind, text);
    const count = `${pieces.length.toLocaleString("en")} token${pieces.length === 1 ? "" : "s"}`;
    this.output.append(el("h2", "", `${name}: ${count}`), pieceList(pieces));

    if (pieces.some((p) => p.note))
      this.output.append(el("p", "aside", "Dashed pieces are either unknown to the model or only part of a character."));
    const measured = results.tokenizers.find((t) => t.tokenizer === name);
    if (measured)
      this.output.append(el("p", "aside",
        `Over ${results.sentence_pairs.toLocaleString("en")} translated sentences, ${name} used ` +
        `${measured.token_ratio.toFixed(2)} Turkish tokens for every English token.`));
  }
}

const first = new Slot("Choose a model");
let second: Slot | null = null;
$("slots").append(first.root);

function refresh() {
  first.render(input.value);
  second?.render(input.value);
  addButton.hidden = second !== null || first.model === null;
}

addButton.onclick = () => {
  second = new Slot("Choose a second model", () => {
    second?.root.remove();
    second = null;
    refresh();
    addButton.focus();
  });
  $("slots").append(second.root);
  refresh();
  second.focus();
};

for (const { label, text } of EXAMPLES) {
  const button = el("button", "link", label);
  button.type = "button";
  button.onclick = () => {
    input.value = text;
    refresh();
  };
  $("examples").append(button);
}
input.value = EXAMPLES[0].text;
input.oninput = refresh;
first.choose(String(models.findIndex((m) => m.name === "GPT-4"))); // small, so the page starts with a result
