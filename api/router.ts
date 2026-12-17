// The one serverless function: every /api/* route and every /s/<share> link is rewritten here (see vercel.json).
import type { IncomingMessage, ServerResponse } from "node:http";
import { handleApi } from "../server/api.js";

export default async function handler(req: IncomingMessage, res: ServerResponse) {
  await handleApi(req, res);
}
