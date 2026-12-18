// The blank/noise guard that runs on the phone before the cat-and-dog model.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { plainKind } from "../src/plain";

const fx = JSON.parse(readFileSync(new URL("./fixtures/plain_photos.json", import.meta.url), "utf8"));
const px = (b64: string) => new Uint8Array(Buffer.from(b64, "base64"));

test("real photos are not flagged", () => {
  for (const [name, b] of Object.entries<string>(fx.photos)) assert.equal(plainKind(px(b), fx.n), null, name);
});
test("flat colours and smooth gradients are blank", () => {
  for (const [name, b] of Object.entries<string>(fx.blank)) assert.equal(plainKind(px(b), fx.n), "blank", name);
});
test("random noise is noise", () => {
  for (const [name, b] of Object.entries<string>(fx.noise)) assert.equal(plainKind(px(b), fx.n), "noise", name);
});
