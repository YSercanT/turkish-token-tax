// Loading tokenizers and turning their tokens back into readable text.
// Plain JavaScript because both the page and scripts/verify.mjs (Node) import it.
import { Tokenizer } from "@huggingface/tokenizers";

/** @typedef {{ name: string, repo: string | null, kind: string, mb: number }} Model */
/** @typedef {{ text: string, id: number, note?: string }} Piece */
/** @typedef {{ tokenizer: Tokenizer, unknownId: number | undefined }} Loaded */

/**
 * @param {Model} model
 * @param {(file: string) => Promise<any>} getJson
 * @returns {Promise<Loaded>}
 */
export async function loadTokenizer(model, getJson) {
  const [json, config] = await Promise.all([getJson("tokenizer.json"), getJson("tokenizer_config.json")]);
  // Python's transformers drops extra whitespace for TURNA; its tokenizer.json alone does not.
  if (model.name === "TURNA") {
    json.pre_tokenizer = {
      type: "Sequence",
      pretokenizers: [{ type: "WhitespaceSplit" }, json.pre_tokenizer],
    };
  }
  const { unk_id, unk_token, vocab } = json.model;
  const unknownId = unk_id ?? (unk_token ? vocab[unk_token] : undefined);
  return { tokenizer: new Tokenizer(json, config), unknownId };
}

/** @param {string} repo @param {string} file */
export const hubUrl = (repo, file) => `https://huggingface.co/${repo}/resolve/main/${file}`;

// Byte-level BPE writes each byte as one printable character. This is the reverse table:
// printable Latin-1 bytes stand for themselves, the other bytes were moved to 256 and up.
/** @type {Map<string, number>} */
const byteOf = new Map();
for (let byte = 0, moved = 0; byte < 256; byte++) {
  const printable = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
  byteOf.set(String.fromCharCode(printable ? byte : 256 + moved++), byte);
}

/** @param {number[]} bytes */
const hex = (bytes) => bytes.map((b) => b.toString(16).toUpperCase().padStart(2, "0")).join(" ");
const PARTIAL = "Only part of a character, shown as raw bytes";
const UNKNOWN = "Not in this vocabulary: the model sees only “unknown”";

/** @param {string} token @returns {{ text: string, note?: string }} */
function readByteLevel(token) {
  const bytes = [...token].map((char) => byteOf.get(char));
  if (bytes.includes(undefined)) return { text: token };
  const known = /** @type {number[]} */ (bytes);
  try {
    return { text: new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(new Uint8Array(known)) };
  } catch {
    return { text: hex(known), note: PARTIAL };
  }
}

/** @param {string} token @returns {{ text: string, note?: string }} */
function readSentencePiece(token) {
  const byte = /^<0x([0-9A-F]{2})>$/.exec(token);
  return byte ? { text: byte[1], note: PARTIAL } : { text: token.replaceAll("▁", " ") };
}

/**
 * Split text into the pieces a model sees.
 * @param {Loaded} loaded @param {string} kind @param {string} text @returns {Piece[]}
 */
export function split({ tokenizer, unknownId }, kind, text) {
  const { ids, tokens } = tokenizer.encode(text, { add_special_tokens: false });
  let cursor = 0; // WordPiece drops spaces, so look each piece up in the original text
  return tokens.map((token, i) => {
    /** @type {{ text: string, note?: string }} */
    let piece;
    if (kind === "byte") piece = readByteLevel(token);
    else if (kind === "sentencepiece") piece = readSentencePiece(token);
    else {
      const bare = token.replace(/^##/, "");
      const at = text.indexOf(bare, cursor);
      const spaced = at < 0 ? i > 0 && bare === token : /\s/.test(text.slice(cursor, at));
      if (at >= 0) cursor = at + bare.length;
      piece = { text: (spaced ? " " : "") + bare };
    }
    return ids[i] === unknownId ? { ...piece, id: ids[i], note: UNKNOWN } : { ...piece, id: ids[i] };
  });
}
