// Copies the ONNX Runtime Web WebAssembly files into public/ort so the app serves them itself
// (no CDN needed at runtime).
import { cpSync, mkdirSync, readdirSync, existsSync } from "node:fs";
const src = "node_modules/onnxruntime-web/dist";
const dst = "public/ort";
if (existsSync(src)) {
  mkdirSync(dst, { recursive: true });
  for (const f of readdirSync(src)) {
    if (/^ort-wasm-simd-threaded\.jsep\.(wasm|mjs)$/.test(f)) cpSync(`${src}/${f}`, `${dst}/${f}`);
  }
  console.log("Copied ONNX Runtime wasm files to public/ort");
}
