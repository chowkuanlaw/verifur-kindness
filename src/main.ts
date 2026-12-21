import "./style.css";
import QRCode from "qrcode";
import { api, ApiError, esc, fmtDate, rm } from "./api";
import { dHash, exifTime, loadImage, petCheck, petCheckAvailable, petThreshold, plainPhoto, thumbnail } from "./photo";
import { dailyChart, wireTips } from "./chart";
import { portraitSvg } from "../shared/portrait";

interface State {
  challenge: { id: string; name: string; sponsor_name: string; sponsor_blurb: string; budget_rm: number; start_date: string; end_date: string; day: number; today: string };
  shelters: { id: string; name: string; state: string; blurb: string }[];
  pets: { id: string; shelter_id: string; name: string; species: string; age_text: string; blurb: string; colour: string; boost?: number; waited_long?: boolean }[];
  prices: Record<string, number>; daily_cap: number;
  totals: { paid_rm: number; people: number };
  me: { id: string; nickname: string; shelter_id: string } | null;
  demo_mode: boolean;
}
let S: State;
const app = document.getElementById("app")!;
const shelterName = (id?: string | null) => S.shelters.find((s) => s.id === id)?.name ?? "";

const ACTIONS = [
  { key: "share_pet", path: "share", title: "Share a rescue pet", icon: "📣", desc: "Send a pet's page to friends. Counts when 2 different people open it within 48 hours." },
  { key: "pet_moment", path: "moment", title: "Post a pet moment", icon: "📸", desc: "A fresh photo of your own cat or dog. Checked on your phone: real pet, new photo, not a copy." },
  { key: "myth_quiz", path: "quiz", title: "Bust 5 pet myths", icon: "💡", desc: "A one-minute quiz about adopting and caring for pets. One a day." },
  { key: "shelter_visit", path: "visit", title: "Visit a shelter", icon: "🏡", desc: "Scan the code at the shelter's front desk. Your location confirms you're there." },
];

// ---------------------------------------------------------------- router
type View = (params: URLSearchParams) => Promise<string | void>;
const views: Record<string, View> = { "": home, join, share, moment, quiz, visit, me, sponsor, shelters, shelter, review, qr, care };

async function render() {
  const [path, qs] = location.hash.replace(/^#\/?/, "").split("?");
  const view = views[path] ?? home;
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("on", a.getAttribute("href") === `#/${path}`));
  try {
    S = await api<State>("state");
    renderNav();
    const html = await view(new URLSearchParams(qs ?? ""));
    if (typeof html === "string") { app.innerHTML = html; wire(path); }
    window.scrollTo(0, 0);
  } catch (e) {
    const msg = (e as Error).message;
    if (/No challenge found/.test(msg)) return setupView();
    app.innerHTML = `<section class="card"><h2>Something went wrong</h2><p>${esc(msg)}</p></section>`;
  }
}

/** Empty database: let the reviewer load the fictional demo challenge and the simulated history. */
function setupView() {
  app.innerHTML = `<section class="card"><h2>Set up the demo</h2>
    <p>The database is connected but empty. Load the fictional demo challenge, shelters and pets, plus three weeks of simulated activity.</p>
    <form id="f-seed"><label>Reviewer key<input name="key" type="password" required></label>
    <button class="btn">Load demo data</button><p class="err" role="alert"></p><pre class="small" id="seed-log"></pre></form></section>`;
  const f = app.querySelector<HTMLFormElement>("#f-seed")!;
  f.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const key = String(new FormData(f).get("key"));
    const btn = f.querySelector("button")!;
    btn.disabled = true; btn.textContent = "Loading… (up to a minute)";
    try {
      const r = await api<any>("admin/seed", {}, { "x-admin-key": key });
      sessionStorage.setItem("vf_admin", key);
      app.querySelector("#seed-log")!.textContent = r.log.join("\n");
      setTimeout(() => { location.hash = "#/sponsor"; render(); }, 1500);
    } catch (err) { f.querySelector(".err")!.textContent = (err as Error).message; btn.disabled = false; btn.textContent = "Load demo data"; }
  });
}
window.addEventListener("hashchange", render);
render();

function renderNav() {
  const who = document.getElementById("who")!;
  who.innerHTML = S.me ? `<a href="#/me">${esc(S.me.nickname)}</a>` : `<a href="#/join">Join</a>`;
  document.getElementById("demo")!.hidden = !S.demo_mode;
}

function needLogin(): string | null {
  if (S.me) return null;
  return `<section class="card center"><h2>Join the challenge first</h2><p>It takes 30 seconds: your email and a code.</p>
    <a class="btn" href="#/join?next=${encodeURIComponent(location.hash)}">Join</a></section>`;
}

const page = (title: string, body: string, back = true) =>
  `${back ? `<a class="back" href="#/">← Challenge</a>` : ""}<h1>${title}</h1>${body}`;

// ---------------------------------------------------------------- home
async function home() {
  const c = S.challenge;
  const pct = Math.min(100, (S.totals.paid_rm / c.budget_rm) * 100);
  const daysLeft = Math.max(0, Math.round((Date.parse(c.end_date) - Date.parse(c.today)) / 86_400_000));
  return `
  <section class="hero card">
    <div class="eyebrow">Sponsored by ${esc(c.sponsor_name)}</div>
    <h1>${esc(c.name)}</h1>
    <p>${esc(c.sponsor_blurb)}</p>
    <div class="progress" role="progressbar" aria-valuenow="${pct.toFixed(0)}" aria-valuemin="0" aria-valuemax="100"><span style="width:${pct}%"></span></div>
    <div class="stats"><div><b>${rm(S.totals.paid_rm)}</b><span>released to shelters</span></div>
      <div><b>${rm(c.budget_rm)}</b><span>sponsor budget</span></div>
      <div><b>${S.totals.people.toLocaleString()}</b><span>people taking part</span></div>
      <div><b>${daysLeft}</b><span>days left</span></div></div>
  </section>
  <h2>Do a kindness today</h2>
  <div class="grid">${ACTIONS.map((a) => `
    <a class="card action" href="#/${a.path}"><span class="icon" aria-hidden="true">${a.icon}</span>
      <div><h3>${a.title}</h3><p>${a.desc}</p></div><span class="price">${rm(S.prices[a.key])}</span></a>`).join("")}</div>
  <p class="muted small">Up to ${rm(S.daily_cap)} a day per person. One quiz and one pet moment count each day.</p>
  <section class="card">
    <h2>Why sponsors trust it</h2>
    <ul class="ticks">
      <li><b>Only real kindness is paid.</b> Every day's actions are checked 48 hours after the day ends, by simple rules and a fraud model trained on six kinds of cheating.</li>
      <li><b>Nobody is silently penalised.</b> Unusual days are held for a person to review, and you can appeal any decision.</li>
      <li><b>Money goes straight to shelters.</b> You never handle money; every ringgit is in a public ledger.</li>
    </ul>
    <a href="#/sponsor">See the sponsor dashboard →</a>
  </section>`;
}

// ---------------------------------------------------------------- join
async function join(p: URLSearchParams) {
  const next = p.get("next") || "#/";
  if (S.me) { location.hash = next; return; }
  return page("Join the challenge", `
  <form class="card" id="f-email"><label>Email<input name="email" type="email" required autocomplete="email" placeholder="you@example.com"></label>
    <button class="btn">Send me a code</button><p class="err" role="alert"></p></form>
  <form class="card" id="f-code" hidden>
    <p class="demo-code" hidden></p>
    <label>6-digit code<input name="code" inputmode="numeric" pattern="[0-9]{6}" required autocomplete="one-time-code"></label>
    <label>Name shown to others<input name="nickname" maxlength="30" required placeholder="e.g. Aisyah"></label>
    <label>Shelter your kindness supports<select name="shelter_id">${S.shelters.map((s) => `<option value="${s.id}">${esc(s.name)} (${esc(s.state)})</option>`).join("")}</select></label>
    <button class="btn">Join</button><p class="err" role="alert"></p></form>
  <p class="muted small">We only use your email to sign you in. One account per person; duplicate accounts are not paid.</p>`);
}

// ---------------------------------------------------------------- share
/** The long-wait boost: pets a model trained on real PetFinder.my adoptions expects to wait longest earn more per share. */
function boostNote(boost?: number, waitedLong?: boolean) {
  if (!boost || Math.abs(boost - 1) < 0.05) return "";
  const pay = rm(S.prices.share_pet * boost);
  if (waitedLong && boost > 1) return `<p class="boost up">Long-wait boost: has already waited over 100 days for a home, so each verified share pays ${pay}</p>`;
  return boost > 1
    ? `<p class="boost up">Long-wait boost: likely to wait longer for a home, so each verified share pays ${pay}</p>`
    : `<p class="boost">Likely to find a home sooner, so each verified share pays ${pay}</p>`;
}

async function share() {
  const gate = needLogin(); if (gate) return gate;
  return page("Share a rescue pet", `
  <p>Pick a pet and send their page to friends or a group chat. It counts when <b>2 different people</b> open it within 48 hours. Opening your own link doesn't count.</p>
  <div class="grid pets">${S.pets.map((p) => `
    <article class="card pet">${portraitSvg(p.species, p.colour, 96)}
      <div><h3>${esc(p.name)}</h3><div class="muted small">${esc(p.species)} · ${esc(p.age_text)} · ${esc(shelterName(p.shelter_id))}</div>
      <p>${esc(p.blurb)}</p>${boostNote(p.boost, p.waited_long)}<button class="btn small" data-share="${p.id}">Share ${esc(p.name)}</button></div></article>`).join("")}</div>
  <div id="sheet" class="sheet" hidden></div>`);
}

// ---------------------------------------------------------------- moment
async function moment() {
  const gate = needLogin(); if (gate) return gate;
  const ready = await petCheckAvailable();
  return page("Post a pet moment", `
  <p>Share a photo you took today of your own cat or dog. Checks run on your phone; only a small preview is uploaded.</p>
  ${ready ? "" : `<p class="warn">The cat-and-dog check model isn't installed on this demo yet, so photos can't be verified and won't count. Everything else works.</p>`}
  <div class="card">
    <label class="file"><input type="file" id="photo" accept="image/*"><span>📷 Choose or take a photo</span></label>
    <div id="preview"></div>
    <ul id="checks" class="checks"></ul>
    <form id="f-moment" hidden><label>Caption (optional)<input name="caption" maxlength="140" placeholder="Comot found the sunny spot again"></label>
      <button class="btn">Post moment</button><p class="err" role="alert"></p></form>
  </div>`);
}

// ---------------------------------------------------------------- quiz
async function quiz() {
  const gate = needLogin(); if (gate) return gate;
  return page("Bust 5 pet myths", `<p>Fact or myth? Take your time and read each one; quick-fire answers don't count.</p><div class="card" id="quiz"></div>`);
}

// ---------------------------------------------------------------- visit
async function visit(p: URLSearchParams) {
  const gate = needLogin(); if (gate) return gate;
  const sh = S.shelters.find((s) => s.id === p.get("s"));
  if (sh && p.get("t")) {
    return page(`You're at ${esc(sh.name)}`, `<div class="card"><p>Thanks for visiting! To confirm, we'll check your location once. It's only used to work out the distance to the shelter.</p>
      <button class="btn" id="confirm-visit" data-s="${sh.id}" data-t="${esc(p.get("t"))}">Confirm my visit</button><p class="err" role="alert"></p><div id="visit-result"></div></div>`);
  }
  return page("Visit a shelter", `
  <p>Each shelter has a code at the front desk that changes every day. Scan it with your phone camera to record your visit (${rm(S.prices.shelter_visit)}).</p>
  ${S.shelters.map((s) => `<div class="card row"><div><h3>${esc(s.name)}</h3><div class="muted small">${esc(s.state)} · ${esc(s.blurb)}</div></div>
    ${S.demo_mode ? `<button class="btn ghost small" data-simulate="${s.id}">Simulate a visit (demo)</button>` : ""}</div>`).join("")}
  ${S.demo_mode ? `<p class="muted small">Demo: these shelters are fictional, so you can simulate a visit. Simulated visits are labelled in the data.</p>` : ""}
  <div id="visit-result"></div>`);
}

// ---------------------------------------------------------------- me
const STATUS: Record<string, [string, string]> = {
  pending: ["waiting", "Waiting for checks"], paid: ["good", "Paid"], held: ["warn", "Held for review"],
  rejected: ["bad", "Not paid"], none: ["waiting", "Nothing to pay"], appealed: ["warn", "Appeal sent"], approved: ["good", "Approved after review"], denied: ["bad", "Not approved"],
};
const TYPE_NAME: Record<string, string> = { share_pet: "Shared", pet_moment: "Pet moment", myth_quiz: "Myth quiz", shelter_visit: "Shelter visit" };

async function me() {
  const gate = needLogin(); if (gate) return gate;
  const m = await api<any>("me");
  const pending = m.days.filter((d: any) => d.status === "pending").reduce((s: number, d: any) => s + d.amount_rm, 0);
  return page(`Hi, ${esc(m.account.nickname)}`, `
  <div class="stats card"><div><b>${rm(m.paid_rm)}</b><span>you've released to shelters</span></div>
    <div><b>${rm(pending)}</b><span>waiting for checks</span></div><div><b class="name">${esc(shelterName(m.account.shelter_id))}</b><span>your shelter</span></div></div>
  <p class="muted small">Each day is checked 48 hours after it ends, so friends have time to open your links. If a day is held or not paid, you'll see why, and you can appeal.</p>
  ${m.days.length ? "" : `<div class="card center"><p>No kindness yet today.</p><a class="btn" href="#/">Do your first kindness</a></div>`}
  ${m.days.map((d: any) => {
    const [cls, label] = STATUS[d.status] ?? ["waiting", d.status];
    return `<section class="card day">
      <header><h3>${esc(fmtDate(d.date))}</h3><span class="badge ${cls}">${label}${d.status === "pending" ? ` until ${esc(fmtDate(d.settles_on))}` : ""}</span><b>${rm(d.amount_rm)}</b></header>
      ${d.reasons.length ? `<p class="reasons">Why: ${d.reasons.map(esc).join("; ")}.</p>` : ""}
      ${d.reviewer_note ? `<p class="reasons">Reviewer: ${esc(d.reviewer_note)}</p>` : ""}
      <ul class="acts">${d.actions.map((a: any) => `<li><span>${TYPE_NAME[a.type]}${a.pet_name ? ` ${esc(a.pet_name)}` : ""}${a.type === "myth_quiz" && a.quiz_correct !== null ? ` (${a.quiz_correct}/5 right)` : ""}</span>
        <span class="${a.check.ok ? "ok" : "no"}">${a.check.ok ? "✓" : "•"} ${esc(a.check.note)}</span>
        ${a.share_url ? `<button class="link" data-copy="${esc(a.share_url)}">Copy link</button>` : ""}</li>`).join("")}</ul>
      ${["held", "rejected"].includes(d.status) ? `<form class="appeal" data-day="${d.day}"><label>Tell a reviewer what happened<textarea name="note" maxlength="500" required placeholder="e.g. My colleagues and I did the challenge together at the office."></textarea></label>
        <button class="btn small">Send appeal</button></form>` : ""}
    </section>`;
  }).join("")}
  <button class="btn ghost" id="logout">Sign out</button>`, false);
}

// ---------------------------------------------------------------- sponsor
async function sponsor() {
  const d = await api<any>("sponsor");
  const mny = d.money, v = d.model.validation ?? {}, r0 = d.model.rules_only ?? {}, ho = d.model.holdout ?? {}, hf = ho.final ?? {};
  const totalVerified = Object.values(d.verified_actions as Record<string, number>).reduce((s, x) => s + x, 0);
  const sim = d.simulated;
  return page("Sponsor dashboard", `
  <p class="muted">${esc(d.challenge.name)} · ${esc(d.challenge.sponsor_name)} · day ${d.challenge.day + 1} of 42</p>
  ${sim ? `<p class="warn">This demo includes three weeks of <b>simulated</b> activity (honest people plus six kinds of cheating) so you can see how verification behaves. Real sign-ups are added on top.</p>` : ""}
  <div class="tiles">
    <div class="tile"><span>Released to shelters</span><b>${rm(mny.paid_rm)}</b><small>of ${rm(mny.budget_rm)} budget</small></div>
    <div class="tile"><span>Verified kind actions</span><b>${totalVerified.toLocaleString()}</b><small>${d.people.toLocaleString()} people</small></div>
    <div class="tile"><span>Stopped by the fraud model</span><b>${rm(mny.stopped_by_model_rm)}</b><small>+ ${rm(mny.in_review_rm)} in review</small></div>
    <div class="tile"><span>Cost per verified action</span><b>${totalVerified ? rm(mny.paid_rm / totalVerified) : "–"}</b><small>${rm(mny.pending_rm)} waiting for checks</small></div>
  </div>
  <section class="card"><h2>Money per day</h2>${dailyChart(d.by_day)}</section>
  <div class="grid two">
    <section class="card"><h2>Verified actions</h2><table class="data">
      ${ACTIONS.map((a) => `<tr><td>${a.icon} ${a.title}</td><td>${(d.verified_actions[a.key] ?? 0).toLocaleString()}</td></tr>`).join("")}</table></section>
    <section class="card"><h2>Shelters funded</h2><table class="data">
      ${d.shelters.map((s: any) => `<tr><td><a href="#/shelter?id=${s.id}">${esc(s.name)}</a></td><td>${rm(s.rm)}</td></tr>`).join("") || `<tr><td>None yet</td></tr>`}</table></section>
  </div>
  <section class="card"><h2>Released in stages, against care updates</h2>
    <p class="muted small">Shelters receive earned money each time they post a new photo of a funded pet. The photo is checked on the phone (a real cat or dog, not a copy of an earlier photo, the same animal as before); anything unclear goes to a person.</p>
    <div class="tiles"><div class="tile"><span>Released after a care update</span><b>${rm(mny.released_after_care_rm ?? 0)}</b><small>simulated history counts as released</small></div>
      <div class="tile"><span>Waiting for the next care update</span><b>${rm(mny.waiting_for_care_update_rm ?? 0)}</b><small>earned, not yet released</small></div></div>
    ${careFeed(d.care_updates ?? [])}</section>
  ${sim ? `<section class="card"><h2>Check on the simulated history</h2>
    <p>Because we know which simulated accounts were cheating, we can measure the system directly:</p>
    <div class="tiles">
      <div class="tile"><span>Cheaters' money that got paid</span><b>${sim.cheat_rm ? ((sim.cheat_paid_rm / sim.cheat_rm) * 100).toFixed(1) : "0"}%</b><small>${rm(sim.cheat_paid_rm)} of ${rm(sim.cheat_rm)} that passed the basic checks</small></div>
      <div class="tile"><span>Honest money paid</span><b>${sim.honest_rm ? ((sim.honest_paid_rm / sim.honest_rm) * 100).toFixed(1) : "0"}%</b><small>${rm(sim.honest_review_rm)} more is waiting for review</small></div>
    </div></section>` : ""}
  <section class="card"><h2>How verification works</h2>
    <ol class="steps">
      <li><b>Basic checks</b> on every action: a share needs 2 different people to open it, a photo must be a real cat or dog, new and not a copy, a quiz must be read, a visit needs the shelter's daily code and your location. Max ${rm(3)} a day per person.</li>
      <li><b>Fraud model</b> (boosted trees, ${d.model.trees} trees, ${d.model.features ?? 30} behaviour features) scores each person's day 48 hours after it ends.</li>
      <li><b>Extreme-signal check</b> catches new kinds of cheating the model has not seen: two signals far outside honest behaviour put the day on hold, three reject it.</li>
      <li><b>People decide the grey cases.</b> Held days go to a reviewer, and anyone can appeal.</li>
    </ol>
    <p class="muted small">Tested in the Kaggle notebook on simulated Malaysian participants the model never saw (a locked quarter of people and cheating groups): with the basic checks alone, ${rm(Number(ho.rules_only?.["RM to cheats per RM1,000 paid"] ?? r0["RM to cheats per RM1,000 paid"] ?? 0))} of every RM1,000 reaches cheaters; with the full system, ${rm(Number(hf["RM to cheats per RM1,000 paid"] ?? v["RM to cheats per RM1,000 paid"] ?? 0))}. ${Number(hf["Honest money delayed for review (%)"] ?? v["Honest money delayed for review (%)"] ?? 0).toFixed(1)}% of honest money is held for review.</p>
  </section>`);
}

// ---------------------------------------------------------------- shelters
async function shelters() {
  const d = await api<any>("sponsor");
  const by = new Map(d.shelters.map((s: any) => [s.id, s]));
  return page("Shelters", S.shelters.map((s) => {
    const x: any = by.get(s.id);
    return `<a class="card row" href="#/shelter?id=${s.id}"><div><h3>${esc(s.name)}</h3><div class="muted small">${esc(s.state)} · ${esc(s.blurb)}</div></div><b>${rm(x?.rm ?? 0)}</b></a>`;
  }).join("") + `<p class="muted small">Demo: all shelters are fictional.</p>`);
}

async function shelter(p: URLSearchParams) {
  const d = await api<any>(`shelter?id=${encodeURIComponent(p.get("id") ?? "")}`);
  return `<a class="back" href="#/shelters">← Shelters</a><h1>${esc(d.shelter.name)}</h1><p class="muted">${esc(d.shelter.blurb)}</p>
  <div class="tiles"><div class="tile"><span>Earned from verified kindness</span><b>${rm(d.total_rm)}</b><small>from ${d.people} people</small></div>
    <div class="tile"><span>Waiting for a care update</span><b>${rm(d.money?.waiting_rm ?? 0)}</b><small>${rm(d.money?.released_rm ?? 0)} released so far</small></div></div>
  <h2>Care updates</h2>${careFeed(d.care ?? [])}
  <h2>Pet moments from supporters</h2>
  <div class="feed">${d.feed.map((m: any) => `<figure><img src="${m.thumb}" alt="Pet photo by ${esc(m.nickname)}"><figcaption>${esc(m.caption || "")}<span>${esc(m.nickname)}</span></figcaption></figure>`).join("") || `<p class="muted">No pet moments yet.</p>`}</div>`;
}

// ---------------------------------------------------------------- reviewer
const adminKey = () => sessionStorage.getItem("vf_admin") ?? "";
async function review() {
  if (!adminKey()) {
    return page("Reviewer", `<form class="card" id="f-admin"><label>Reviewer key<input name="key" type="password" required></label><button class="btn">Open the review queue</button>
      ${S.demo_mode ? `<p class="muted small">Demo key: <code>demo-admin</code></p>` : ""}</form>`);
  }
  let d: any;
  try { d = await api<any>("admin/review", undefined, { "x-admin-key": adminKey() }); }
  catch (e) { sessionStorage.removeItem("vf_admin"); throw e; }
  return page("Review queue", `
  <div class="card row"><div><b>Settle days</b><div class="muted small">Runs automatically every night. Each day is settled 48 hours after it ends.</div></div>
    <div><button class="btn small" id="settle">Settle due days</button>${S.demo_mode ? ` <button class="btn ghost small" id="settle-now">Demo: settle up to today</button>` : ""}</div></div>
  <p id="settle-result" class="muted"></p>
  <p><a href="#/qr">Print today's shelter codes →</a> · <a href="#/care">Shelter care updates →</a></p>
  ${d.items.map((it: any) => `<section class="card day">
    <header><h3>${esc(it.nickname)} · ${esc(fmtDate(it.date))}</h3><span class="badge ${STATUS[it.status]?.[0]}">${STATUS[it.status]?.[1]}</span><b>${rm(it.amount_rm)}</b></header>
    <p class="small">Model score ${(it.score * 100).toFixed(1)}% (held from ${(d.thresholds.hold * 100).toFixed(1)}%, rejected from ${(d.thresholds.reject * 100).toFixed(0)}%) · ${esc(it.actions.join(", "))}${it.simulated ? ` · <span class="badge waiting">simulated: ${esc(it.simulated.replace("_", " "))}</span>` : ""}</p>
    ${it.reasons.length ? `<p class="reasons">Unusual: ${it.reasons.map(esc).join("; ")}.</p>` : `<p class="reasons">Flagged by the model's overall score.</p>`}
    ${it.appeal_note ? `<blockquote>${esc(it.appeal_note)}</blockquote>` : ""}
    <form class="decide" data-acct="${esc(it.account_id)}" data-day="${it.day}"><input name="note" maxlength="500" placeholder="Note to the person (optional)">
      <button class="btn small" name="ok" value="1">Approve and pay</button><button class="btn ghost small" name="ok" value="0">Don't pay</button></form>
  </section>`).join("") || `<div class="card center">Nothing waiting for review.</div>`}`, false);
}

const CARE_STATUS: Record<string, [string, string]> = {
  released: ["good", "Released"], approved: ["good", "Approved by a person"], review: ["warn", "Waiting for a person"], declined: ["bad", "Declined"],
};
function careFeed(items: any[]) {
  return items.length ? `<div class="feed">${items.map((u: any) => `<figure><img src="${u.thumb}" alt="Care update photo of ${esc(u.pet)}">
    <figcaption>${esc(u.pet)} · ${esc(u.shelter)}<span class="badge ${CARE_STATUS[u.status]?.[0] ?? "waiting"}">${CARE_STATUS[u.status]?.[1] ?? esc(u.status)}</span>
    ${u.released_rm ? `<span>${rm(u.released_rm)} released</span>` : ""}</figcaption></figure>`).join("")}</div>`
    : `<p class="muted">No care updates yet.</p>`;
}

async function care() {
  if (!adminKey()) { location.hash = "#/review"; return; }
  const d = await api<any>("admin/care", undefined, { "x-admin-key": adminKey() });
  const ready = await petCheckAvailable();
  return page("Shelter care updates", `
  <p class="muted">A shelter posts a new photo of a funded pet to release the money it has earned. In the demo, shelter staff use the reviewer key.</p>
  ${ready ? "" : `<p class="warn">The cat-and-dog check model isn't installed on this demo, so care photos will wait for a person.</p>`}
  <div class="card"><form id="f-care">
    <label>Pet<select name="pet_id">${d.pets.map((p: any) => `<option value="${esc(p.id)}">${esc(p.name)} · ${esc(p.shelter)}</option>`).join("")}</select></label>
    <label class="file"><input type="file" id="care-photo" accept="image/*"><span>📷 Choose or take a photo of the pet</span></label>
    <div id="care-preview"></div><ul id="care-checks" class="checks"></ul>
    <label>Caption (optional)<input name="caption" maxlength="140" placeholder="Belang after his vaccination"></label>
    <button class="btn" disabled>Post care update</button><p class="err" role="alert"></p><p id="care-result" class="muted"></p></form></div>
  <h2>Waiting for a person</h2>
  ${d.waiting.map((u: any) => `<section class="card day"><header><h3>${esc(u.pet)} · ${esc(u.shelter)}</h3><span class="badge warn">${esc(u.reason)}</span></header>
    <img class="preview" src="${u.thumb}" alt="Care update photo of ${esc(u.pet)}">
    <p class="small">${u.same_pet_dist === null ? "No earlier care photo of this pet" : `Distance to this pet's earlier photos ${u.same_pet_dist.toFixed(2)}`}${u.copy_dist === null ? "" : ` · to the closest earlier photo ${u.copy_dist.toFixed(2)}`}</p>
    <form class="care-decide" data-id="${esc(u.id)}"><input name="note" maxlength="500" placeholder="Note (optional)">
      <button class="btn small" name="ok" value="1">Approve and release</button><button class="btn ghost small" name="ok" value="0">Decline</button></form></section>`).join("")
    || `<div class="card center">Nothing waiting.</div>`}
  <h2>Recent care updates</h2>${careFeed(d.recent)}`, false);
}

async function qr() {
  if (!adminKey()) { location.hash = "#/review"; return; }
  const d = await api<any>("admin/qr", undefined, { "x-admin-key": adminKey() });
  const cards = await Promise.all(d.shelters.map(async (s: any) => {
    const url = location.origin + s.path;
    return `<div class="card center qr"><h3>${esc(s.name)}</h3><img alt="QR code for ${esc(s.name)}" src="${await QRCode.toDataURL(url, { width: 220, margin: 1 })}">
      <p class="small">Valid ${esc(fmtDate(d.date))} (and the day after)</p><a class="small" href="${esc(s.path)}">Open link</a></div>`;
  }));
  return page("Today's shelter codes", `<p class="muted">Print these for each shelter's front desk. They change every day, so an old photo of a code doesn't work.</p><div class="grid">${cards.join("")}</div>`);
}

// ---------------------------------------------------------------- interactions
function wire(path: string) {
  wireTips(app);
  const err = (form: Element, e: unknown) => { const p = form.querySelector(".err"); if (p) p.textContent = (e as Error).message; };

  // join
  const fe = app.querySelector<HTMLFormElement>("#f-email"), fc = app.querySelector<HTMLFormElement>("#f-code");
  let email = "";
  fe?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    email = String(new FormData(fe).get("email"));
    try {
      const r = await api<any>("auth/start", { email });
      fe.hidden = true; fc!.hidden = false;
      const dc = fc!.querySelector<HTMLElement>(".demo-code")!;
      if (r.demo_code) { dc.hidden = false; dc.innerHTML = `Demo mode: no email is sent. Your code is <b>${esc(r.demo_code)}</b>.`; }
      else dc.textContent = `We've emailed a code to ${email}.`, (dc.hidden = false);
    } catch (e) { err(fe, e); }
  });
  fc?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const f = new FormData(fc);
    try {
      await api("auth/verify", { email, code: f.get("code"), nickname: f.get("nickname"), shelter_id: f.get("shelter_id") });
      location.hash = new URLSearchParams(location.hash.split("?")[1] ?? "").get("next") || "#/";
    } catch (e) { err(fc, e); }
  });

  // share
  app.querySelectorAll<HTMLButtonElement>("[data-share]").forEach((b) => b.addEventListener("click", async () => {
    b.disabled = true;
    try {
      const r = await api<any>("share", { pet_id: b.dataset.share });
      const url = location.origin + r.url;
      const text = `Meet ${r.pet}, a rescue pet waiting for a home 🐾 ${url}`;
      const sheet = app.querySelector<HTMLElement>("#sheet")!;
      sheet.hidden = false;
      sheet.innerHTML = `<div class="card"><h3>Your link for ${esc(r.pet)}</h3><input readonly value="${esc(url)}">
        <div class="row-btns">${"share" in navigator ? `<button class="btn small" id="native-share">Share…</button>` : ""}
        <a class="btn small" target="_blank" rel="noopener" href="https://wa.me/?text=${encodeURIComponent(text)}">WhatsApp</a>
        <button class="btn ghost small" id="copy">Copy link</button><button class="btn ghost small" id="close">Done</button></div>
        <p class="muted small">Track it under <a href="#/me">My kindness</a>.</p></div>`;
      sheet.querySelector("#native-share")?.addEventListener("click", () => navigator.share({ text, url }).catch(() => {}));
      sheet.querySelector("#copy")!.addEventListener("click", () => navigator.clipboard.writeText(url));
      sheet.querySelector("#close")!.addEventListener("click", () => (sheet.hidden = true));
    } catch (e) { alert((e as Error).message); } finally { b.disabled = false; }
  }));

  // moment
  const photo = app.querySelector<HTMLInputElement>("#photo");
  let pending: { photo_hash: string; photo_hash_mirror: string; photo_embed: string | null; photo_embed_mirror: string | null;
                 exif_time: string | null; pet_prob: number | null; thumb: string } | null = null;
  photo?.addEventListener("change", async () => {
    const file = photo.files?.[0];
    if (!file) return;
    const checks = app.querySelector("#checks")!, fm = app.querySelector<HTMLFormElement>("#f-moment")!;
    const line = (ok: boolean | null, text: string) => `<li class="${ok === null ? "" : ok ? "ok" : "no"}">${ok === null ? "…" : ok ? "✓" : "✕"} ${text}</li>`;
    checks.innerHTML = line(null, "Checking your photo…");
    try {
      const img = await loadImage(file);
      const thumb = thumbnail(img);
      app.querySelector("#preview")!.innerHTML = `<img class="preview" src="${thumb}" alt="Your photo">`;
      // A blank, smooth or noise image is not a photo, so it counts as "not a cat or dog" (pet_prob 0).
      const plain = plainPhoto(img);
      const [time, pc, pass] = await Promise.all([exifTime(file),
        plain ? Promise.resolve({ prob: 0, embed: null, embed_mirror: null }) : petCheck(img), petThreshold()]);
      const prob = pc.prob;
      pending = { photo_hash: dHash(img), photo_hash_mirror: dHash(img, true), photo_embed: pc.embed, photo_embed_mirror: pc.embed_mirror,
                  exif_time: time, pet_prob: prob, thumb };
      const age = time ? (Date.now() - Date.parse(time.replace(/^(\d{4}):(\d{2}):(\d{2})/, "$1-$2-$3").replace(" ", "T") + "+08:00")) / 3_600_000 : null;
      checks.innerHTML = [
        plain === "blank" ? line(false, "This photo looks blank. Please share a photo of your cat or dog")
          : plain === "noise" ? line(false, "This looks like random noise, not a photo of a cat or dog")
          : prob === null || pass === null ? line(false, "Cat-and-dog check not available on this demo")
          : line(prob >= pass, prob >= pass ? "Looks like a cat or dog" : "This doesn't look like a cat or dog"),
        time === null ? line(null, "No camera time found; that's fine, but photos straight from your camera work best")
          : line(age! <= 24, age! <= 24 ? "Taken in the last 24 hours" : "Taken more than 24 hours ago; please share a fresh photo"),
        line(null, "We'll also check it isn't a copy of someone else's photo"),
      ].join("");
      fm.hidden = false;
    } catch (e) { checks.innerHTML = line(false, `Couldn't read this photo (${esc((e as Error).message)})`); }
  });
  app.querySelector<HTMLFormElement>("#f-moment")?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    if (!pending) return;
    const f = ev.target as HTMLFormElement;
    try {
      await api("moment", { ...pending, caption: new FormData(f).get("caption") });
      location.hash = "#/me";
    } catch (e) { err(f, e); }
  });

  if (path === "quiz" && S.me) runQuiz();

  // visit
  app.querySelector<HTMLButtonElement>("#confirm-visit")?.addEventListener("click", (ev) => {
    const b = ev.target as HTMLButtonElement;
    b.disabled = true;
    navigator.geolocation.getCurrentPosition(
      (pos) => submitVisit({ shelter_id: b.dataset.s, token: b.dataset.t, lat: pos.coords.latitude, lng: pos.coords.longitude }),
      () => submitVisit({ shelter_id: b.dataset.s, token: b.dataset.t }),
      { enableHighAccuracy: true, timeout: 15000 });
  });
  app.querySelectorAll<HTMLButtonElement>("[data-simulate]").forEach((b) => b.addEventListener("click", () =>
    submitVisit({ shelter_id: b.dataset.simulate, simulate: true })));

  // me
  app.querySelectorAll<HTMLFormElement>("form.appeal").forEach((f) => f.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    await api("appeal", { day: Number(f.dataset.day), note: new FormData(f).get("note") });
    render();
  }));
  app.querySelectorAll<HTMLButtonElement>("[data-copy]").forEach((b) => b.addEventListener("click", () => {
    navigator.clipboard.writeText(location.origin + b.dataset.copy); b.textContent = "Copied";
  }));
  app.querySelector("#logout")?.addEventListener("click", async () => { await api("auth/logout", {}); location.hash = "#/"; render(); });

  // shelter care updates
  const carePhoto = app.querySelector<HTMLInputElement>("#care-photo"), careForm = app.querySelector<HTMLFormElement>("#f-care");
  let carePending: { photo_embed: string | null; photo_embed_mirror: string | null; pet_prob: number | null; thumb: string } | null = null;
  carePhoto?.addEventListener("change", async () => {
    const file = carePhoto.files?.[0];
    if (!file || !careForm) return;
    const checks = app.querySelector("#care-checks")!;
    const line = (ok: boolean | null, text: string) => `<li class="${ok === null ? "" : ok ? "ok" : "no"}">${ok === null ? "…" : ok ? "✓" : "✕"} ${text}</li>`;
    checks.innerHTML = line(null, "Checking the photo…");
    try {
      const img = await loadImage(file);
      const thumb = thumbnail(img);
      app.querySelector("#care-preview")!.innerHTML = `<img class="preview" src="${thumb}" alt="Care update photo">`;
      const plain = plainPhoto(img);
      const [pc, pass] = await Promise.all([plain ? Promise.resolve({ prob: 0, embed: null, embed_mirror: null }) : petCheck(img), petThreshold()]);
      carePending = { photo_embed: pc.embed, photo_embed_mirror: pc.embed_mirror, pet_prob: pc.prob, thumb };
      checks.innerHTML = [pc.prob === null || pass === null ? line(false, "Cat-and-dog check not available; a person will check this photo")
        : line(pc.prob >= pass, pc.prob >= pass ? "Looks like a cat or dog" : "This doesn't look like a cat or dog"),
        line(null, "We'll check it's a new photo of the same pet")].join("");
      careForm.querySelector("button")!.disabled = false;
    } catch (e) { checks.innerHTML = line(false, `Couldn't read this photo (${esc((e as Error).message)})`); }
  });
  careForm?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    if (!carePending) return;
    const fd = new FormData(careForm);
    try {
      const r = await api<any>("admin/care", { ...carePending, pet_id: fd.get("pet_id"), caption: fd.get("caption") }, { "x-admin-key": adminKey() });
      app.querySelector("#care-result")!.textContent = r.status === "released" ? `Released ${rm(r.released_rm)} to the shelter. ${r.reason}.` : `Sent to a person: ${r.reason}.`;
      setTimeout(render, 1500);
    } catch (e) { err(careForm, e); }
  });
  app.querySelectorAll<HTMLFormElement>("form.care-decide").forEach((f) => f.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const ok = ((ev as SubmitEvent).submitter as HTMLButtonElement)?.value === "1";
    await api("admin/care-review", { id: f.dataset.id, approve: ok, note: new FormData(f).get("note") }, { "x-admin-key": adminKey() });
    f.closest("section")!.remove();
  }));

  // reviewer
  app.querySelector<HTMLFormElement>("#f-admin")?.addEventListener("submit", (ev) => {
    ev.preventDefault();
    sessionStorage.setItem("vf_admin", String(new FormData(ev.target as HTMLFormElement).get("key")));
    render();
  });
  const settleBtn = async (demo: boolean) => {
    const out = app.querySelector("#settle-result")!;
    out.textContent = "Settling…";
    try {
      const r = await api<any>("admin/settle", { demo_now: demo }, { "x-admin-key": adminKey() });
      out.textContent = `Settled ${r.settled} account-days: ${r.paid} paid, ${r.held} held, ${r.rejected} not paid; ${rm(r.paid_rm)} released.`;
      setTimeout(render, 1500);
    } catch (e) { out.textContent = (e as Error).message; }
  };
  app.querySelector("#settle")?.addEventListener("click", () => settleBtn(false));
  app.querySelector("#settle-now")?.addEventListener("click", () => settleBtn(true));
  app.querySelectorAll<HTMLFormElement>("form.decide").forEach((f) => f.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const ok = ((ev as SubmitEvent).submitter as HTMLButtonElement)?.value === "1";
    await api("admin/review", { account_id: f.dataset.acct, day: Number(f.dataset.day), approve: ok, note: new FormData(f).get("note") },
      { "x-admin-key": adminKey() });
    f.closest("section")!.remove();
  }));
}

async function submitVisit(body: Record<string, unknown>) {
  const out = app.querySelector("#visit-result")!;
  try {
    const r = await api<any>("visit", body);
    out.innerHTML = `<div class="card"><p>${r.qr_ok ? "✓ Shelter code accepted." : "✕ That shelter code isn't valid today."} ${
      r.distance_km === null ? "We couldn't get your location, so this visit can't be confirmed." : r.distance_km <= 1 ? `✓ You're at the shelter.` : `✕ You seem to be ${r.distance_km} km away.`}</p>
      <a href="#/me">See it in My kindness →</a></div>`;
  } catch (e) { out.innerHTML = `<p class="err">${esc((e as Error).message)}</p>`; }
}

async function runQuiz() {
  const box = app.querySelector<HTMLElement>("#quiz")!;
  let qs: { id: string; text: string }[];
  try { qs = (await api<any>("quiz")).questions; } catch (e) { box.textContent = (e as Error).message; return; }
  const answers: { id: string; answer: boolean; ms: number }[] = [];
  const ask = (i: number) => {
    const t0 = performance.now();
    box.innerHTML = `<div class="muted small">Question ${i + 1} of ${qs.length}</div><p class="q">${esc(qs[i].text)}</p>
      <div class="row-btns"><button class="btn" data-a="1">Fact</button><button class="btn" data-a="0">Myth</button></div>`;
    box.querySelectorAll<HTMLButtonElement>("[data-a]").forEach((b) => b.addEventListener("click", () => {
      answers.push({ id: qs[i].id, answer: b.dataset.a === "1", ms: Math.round(performance.now() - t0) });
      if (i + 1 < qs.length) ask(i + 1); else finish();
    }));
  };
  const finish = async () => {
    box.innerHTML = "Checking…";
    try {
      const r = await api<any>("quiz", { answers });
      box.innerHTML = `<h3>You got ${r.correct} of ${r.total} right</h3>${r.results.map((x: any) => `
        <div class="qa ${x.yours === x.answer ? "ok" : "no"}"><b>${x.answer ? "Fact" : "Myth"}:</b> ${esc(x.text)}<p>${esc(x.explain)}</p></div>`).join("")}
        <p class="muted small">Thanks for learning! Your quiz counts towards today's kindness.</p><a class="btn" href="#/me">My kindness</a>`;
    } catch (e) { box.innerHTML = `<p class="err">${esc((e as Error).message)}</p>`; }
  };
  ask(0);
}
