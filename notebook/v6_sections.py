"""v6 notebook sections (15-18): new-account probation, the mimic attack, the quiet-cheater ceiling, what to keep.

Imported by build_notebook.py, which passes in its md() and code() helpers.
"""


def add_v6_sections(md, code):
    md(r'''
## 15. v6: new-account probation

Section 10 shows that most of the cheat money the final system still pays falls on an account's **first three days**, before it has a history. A probation holds back some of a new account's money until **day 4**, and the account's day-4 decision, made with more history, settles it: if that decision is *pay*, the money is paid late; *hold* sends it to a reviewer; *reject* rejects it. An account with no activity after its third day is re-checked on day 4 with what is known by then (here: its last early-day decision).

The policies tested, all on top of the final system's decisions on the **same locked holdout as section 8** (lines drawn on training data only):

- **A. Hold all first-three-day money** until day 4.
- **A3. A, lifted early** once the account makes a shelter visit with a valid QR scan (hard to fake: it needs a trip to a shelter).
- **B. Cap at RM1 a day** for the first three days; the rest waits for day 4.
- **C. Hold only pet-moment money** for the first three days (photos are what copy-cats post, and a copied photo is often only recognised once its source has been seen).
- **D. Hold only when a sign-up signal fires**: the account shares a device or network with an account the system flagged on an earlier day, or it started together with more accounts on the same devices or networks than 99% of honest training accounts did.

Honest people pay for a probation in **late money** (paid up to three days late) as well as in held and rejected money, so all three are shown.
''')
    code(r'''
s_te, h_te, r_te = holdout_dec[FIN][0], holdout_dec[FIN][1], holdout_dec[FIN][2]
F_tr = F[~test_mask].reset_index(drop=True)
young = (F_test.account_age_days <= YOUNG_DAYS).to_numpy()
leaked = F_test.day_fraud_pay_rm.to_numpy() * ~(h_te | r_te)
print(f"Cheat money the final system pays on the locked set: RM{leaked.sum():.2f} of RM{F_test.day_fraud_pay_rm.sum():,.0f} tried; "
      f"{100 * leaked[young].sum() / max(leaked.sum(), 1e-9):.0f}% of it on accounts' first three days.")
display(F_test.assign(leaked=leaked)[leaked > 0].groupby(["label", "account_age_days"]).leaked.agg(["sum", "size"])
        .rename(columns={"sum": "RM paid to cheats", "size": "account-days"}).round(2))
trusted = verified_visit_to_date(acts, F_test)
shares_flagged, burst = signup_signals(acts, F_test, h_te | r_te)
_, burst_tr = signup_signals(acts, F_tr, np.zeros(len(F_tr), bool))
BURST_LIMIT = float(np.quantile(burst_tr[(F_tr.label == "honest").to_numpy()], 0.99))
signup_flag = shares_flagged | (burst > BURST_LIMIT)
pm_pay = acts[acts.action_type == "pet_moment"].groupby(["account_id", "day"]).rule_pay_rm.sum()
pm_wait = pd.Series(list(zip(F_test.account_id, F_test.day))).map(pm_pay).fillna(0).to_numpy()
print(f"Sign-up burst limit (99% of honest training accounts): {BURST_LIMIT:.0f} other accounts")
pd.DataFrame({"first-three-day rows where a sign-up signal fires (%)":
              100 * pd.Series(signup_flag[young]).groupby(F_test.label[young].to_numpy()).mean()}).round(1)
''')
    code(r'''
POLICIES = {
    "v5 as deployed (no probation)": dict(mode="none"),
    "A. Hold all first-three-day money until day 4": dict(mode="hold"),
    "A3. A, lifted after a verified shelter visit": dict(mode="hold", trusted=trusted),
    "B. Pay up to RM1 a day at once, rest at day 4": dict(mode="cap", cap_rm=1.0),
    "C. Hold only pet-moment money until day 4": dict(mode="part", wait_rm=pm_wait),
    "D. Hold until day 4 only if a sign-up signal fires": dict(mode="hold", targeted=signup_flag),
}
POLICY_COLS = ["RM to cheats per RM1,000 paid", "Honest money delayed for review (%)", "Honest money rejected (%)",
               "Honest money paid up to 3 days late (%)", "Honest people with some first-days money delayed (%)",
               "Honest people with a rejected day (%)"]
pol_point, pol_ci, pol_cells = {}, {}, {}
for name, kw in POLICIES.items():
    o = apply_probation(F_test, h_te, r_te, **kw)
    pol_point[name] = probation_metrics(F_test, o)
    pol_ci[name] = probation_bootstrap(F_test, o, n_boot=N_BOOT)
    pol_cells[name] = {k: f"{v:.2f}" + (f" ({pol_ci[name].loc[k, 'low']:.2f}–{pol_ci[name].loc[k, 'high']:.2f})"
                                        if k in POLICY_COLS[:3] else "") for k, v in pol_point[name].items()}
print("Locked holdout. Each cell: point estimate (95% interval) for the first three columns.")
pd.DataFrame(pol_cells).T[POLICY_COLS]
''')
    code(r'''
# Keep rule, written down before reading the table: a change is worth keeping if it lowers cheat money per RM1,000 and adds
# at most 0.5 points of honest money held for review and 0.1 points rejected, and (for a probation) pays at most 2% of
# honest money late. The 2% late limit is a product judgement that a sponsor may set differently.
KEEP = {"held_pts": 0.5, "rejected_pts": 0.1, "late_pct": 2.0}
def keep_policy(p, base):
    return bool(p[key] < base[key] - 1e-9
                and p["Honest money delayed for review (%)"] - base["Honest money delayed for review (%)"] <= KEEP["held_pts"]
                and p["Honest money rejected (%)"] - base["Honest money rejected (%)"] <= KEEP["rejected_pts"]
                and p.get("Honest money paid up to 3 days late (%)", 0) <= KEEP["late_pct"])
base_p = pol_point["v5 as deployed (no probation)"]
pol_keep = {k: keep_policy(v, base_p) for k, v in pol_point.items() if k != "v5 as deployed (no probation)"}
A, B, C, D = (pol_point[k] for k in ["A. Hold all first-three-day money until day 4", "B. Pay up to RM1 a day at once, rest at day 4",
                                     "C. Hold only pet-moment money until day 4", "D. Hold until day 4 only if a sign-up signal fires"])
kept_names = [k.split(".")[0] for k, v in pol_keep.items() if v]
display(Markdown(f"""
**Reading the probation table.** On the locked set the final system pays RM{base_p[key]:.2f} of every RM1,000 to cheats.
Holding all of a new account's first three days (A) gives RM{A[key]:.2f}, but pays {A["Honest money paid up to 3 days late (%)"]:.1f}% of honest money late
and touches {A["Honest people with some first-days money delayed (%)"]:.0f}% of honest people, because every honest person is new once.
Holding only pet-moment money (C) gives RM{C[key]:.2f}, with {C["Honest money paid up to 3 days late (%)"]:.1f}% of honest money paid late
({C["Honest people with some first-days money delayed (%)"]:.0f}% of honest people) and {C["Honest money delayed for review (%)"] - base_p["Honest money delayed for review (%)"]:+.2f} points of honest money held for review.
The sign-up signals (D, RM{D[key]:.2f}) fire mostly on click farms, bots and sock puppets that the model already stops; see the table above for
which cheats get through. A RM1 cap (B) gives RM{B[key]:.2f}.
Kept by the rule: {", ".join(kept_names) if kept_names else "none"}.
{f"The leak itself is small, RM{leaked.sum():.2f} in this test set, so the intervals are wide." if leaked.sum() > 0 else "In this run the final system already pays nothing to cheats on the locked set, so no probation can lower it here; the late-payment columns show what each would cost honest people."}
"""))
''')

    md(r'''
## 16. v6: the "mimic", a cheater at honest volumes

The strongest single feature is actions per active day, so the obvious way to beat the model is to act no more than an honest person does. The **mimic** is one person running three sock-puppet accounts at honest volumes: each puppet has its own phone and SIM, does 1–3 actions on an active day, posts real pet photos and answers the quiz at human speed. To pass the two-opener rule the puppets open each other's links from their own phones, plus the odd real friend. Because one person works all three, the puppets act in one sitting, give the same quiz answers on the same day, and sometimes reuse each other's photos.

Four new features **do not count actions**:
- **partner_cosession_frac**: share of the account's actions within 15 minutes of an action by an account it swaps link opens with;
- **quiz_twin_rate**: share of its quizzes where such a link partner gave the identical answers (with at least one wrong) that day;
- **top_opener_share**: share of its link opens made by its two most frequent opening devices;
- **gap_cv_all**: how regular the gaps between its actions are.

The mimic is added to a second simulated world (same people, same honest behaviour, the other six cheats unchanged) and tested **never seen** (removed from training) and **seen**, on a locked holdout split the same way as section 8. The new features go either into the extreme-signal layer only, or into both the model and the layer.
''')
    code(r'''
display(Markdown(attack_recipes_markdown(SimConfig(attacks={"mimic": MIMIC}))))
t0 = time.time()
sim6 = simulate(personas, SimConfig(n_honest=N_HONEST, attacks={**ATTACKS, "mimic": MIMIC}))
acts6 = apply_rules(sim6)
acts6["label"] = acts6.account_id.map(sim6["accounts"].set_index("account_id").label)
F6 = account_day_features(sim6, acts6)
print(f"{len(F6):,} account-days ({(F6.label == 'mimic').sum():,} mimic) built in {time.time() - t0:.0f}s")
F6.groupby("label")[["actions_per_active_day", "reciprocity", "frac_open_by_user_device"] + FEATURES_NOVOLUME].mean() \
  .loc[["honest", "mimic", "slow_cheater", "ring"]].round(2)
''')
    code(r'''
test6 = split_holdout(F6)
F6_tr, F6_te = F6[~test6].reset_index(drop=True), F6[test6].reset_index(drop=True)
SYS6 = {"v5 final": SYSTEMS[FIN],
        "v5 + volume-free signals in the extreme layer": (FEATURES, make_hgb, "v6"),
        "v6: volume-free features in the model and the layer": (FEATURES_V6, make_hgb, "v6")}
mim_te = (F6_te.label == "mimic").to_numpy()
fr6 = F6_te.day_fraud_pay_rm.to_numpy()
mim_rows, mim_dec = {}, {}
for seen in ["never seen", "seen"]:
    tr = F6_tr if seen == "seen" else F6_tr[F6_tr.label != "mimic"].reset_index(drop=True)
    for name, system in SYS6.items():
        s_, h_, r_ = fit_and_decide(tr, F6_te, system)
        m = holdout_metrics(F6_te, s_, h_, r_)
        ci_ = group_bootstrap(F6_te, s_, h_, r_, n_boot=N_BOOT)
        paid_ = ~(h_ | r_)
        m["Mimic money stopped (%)"] = 100 * (fr6 * ~paid_)[mim_te].sum() / max(fr6[mim_te].sum(), 1e-9)
        m["Mimic RM paid"] = float((fr6 * paid_)[mim_te].sum())
        mim_dec[(seen, name)] = (m, ci_)
        mim_rows[f"{name} | mimic {seen}"] = {
            k: f"{m[k]:.2f}" + (f" ({ci_.loc[k, 'low']:.2f}–{ci_.loc[k, 'high']:.2f})" if k in [key, "Honest money delayed for review (%)"] else "")
            for k in [key, "Mimic money stopped (%)", "Mimic RM paid", "Honest money delayed for review (%)", "Honest money rejected (%)",
                      "Honest people with a rejected day (%)"]}
print(f"Mimic cheat money tried on the locked set: RM{fr6[mim_te].sum():.0f}")
pd.DataFrame(mim_rows).T
''')
    code(r'''
u5, uL, u6 = (mim_dec[("never seen", k)][0] for k in SYS6)
s5, sL, s6_ = (mim_dec[("seen", k)][0] for k in SYS6)
# "no worse when seen" compares to the cent per RM1,000, so rounding noise in the paid total does not decide it
kept6 = {k: bool(keep_policy(mim_dec[("never seen", k)][0], u5) and round(mim_dec[("seen", k)][0][key], 2) <= round(s5[key], 2))
         for k in list(SYS6)[1:]}
ci_u5, ci_u6 = mim_dec[("never seen", "v5 final")][1], mim_dec[("never seen", list(SYS6)[2])][1]
kept6_names = [k for k, v in kept6.items() if v]
display(Markdown(f"""
**Reading the mimic table.** Copying honest volumes does not make the mimic invisible: even **never seen in training**, the v5 system stops
{u5["Mimic money stopped (%)"]:.0f}% of its money, because the puppets must open each other's links and that shows in the link graph
(opens by other participants' phones, mutual opening). What gets through costs RM{u5[key]:.2f} per RM1,000 paid
(95% interval RM{ci_u5.loc[key, "low"]:.2f}–{ci_u5.loc[key, "high"]:.2f}). The volume-free signals in the extreme layer bring that to RM{uL[key]:.2f},
and in both the model and the layer to RM{u6[key]:.2f} (RM{ci_u6.loc[key, "low"]:.2f}–{ci_u6.loc[key, "high"]:.2f}); honest money held for review goes from
{u5["Honest money delayed for review (%)"]:.2f}% to {uL["Honest money delayed for review (%)"]:.2f}% and {u6["Honest money delayed for review (%)"]:.2f}%.
{"The intervals overlap, so this is a modest gain, not a proven one." if ci_u6.loc[key, "high"] >= ci_u5.loc[key, "low"] else "The intervals do not overlap."}
**Once the mimic is in the training data**, v5 stops {s5["Mimic money stopped (%)"]:.0f}% of it (RM{s5[key]:.2f} per RM1,000), and with the new features
RM{sL[key]:.2f} and RM{s6_[key]:.2f}. Kept by the rule (lower cheat money never seen, no worse seen, within the honest limits of section 15):
{", ".join(kept6_names) if kept6_names else "none"}.
"""))
''')

    md(r'''
## 17. v6: the most a quiet cheater can take

A cheater who is never caught is limited by the RM3 daily cap: RM84 per account over four weeks. But to stay quiet they must look like an honest participant, and honest people earn far less than the cap, because the cap is set for the busiest day, not the typical one. So the realistic ceiling for a cheater who blends in is what the busiest honest people earn.
''')
    code(r'''
wc = worst_case_quiet_cheater(F, DAILY_CAP_RM, SimConfig().days)
wc["Hard ceiling with a RM1 cap on the first three days"] = worst_case_quiet_cheater(F, DAILY_CAP_RM, SimConfig().days, 1.0)["Hard ceiling, RM per account per 4 weeks"]
mim_per = acts6[acts6.label == "mimic"].groupby("account_id").rule_pay_rm.sum()
wc["Mimic puppet under rules only, median RM per 4 weeks"] = float(mim_per.median())
wc["Mimic puppet under rules only, most RM per 4 weeks"] = float(mim_per.max())
display(pd.Series(wc).round(2).to_frame("RM"))
top1 = wc["Busiest 1% of honest users, RM per 4 weeks (99th percentile)"]
display(Markdown(f"""
**Reading the ceiling.** The cap allows RM{wc["Hard ceiling, RM per account per 4 weeks"]:.0f} per account in four weeks, but the busiest 1% of honest
participants earn RM{top1:.2f} and the median RM{wc["Median honest user, RM per 4 weeks"]:.2f}.
A mimic puppet that copies honest volumes earns a median RM{wc["Mimic puppet under rules only, median RM per 4 weeks"]:.2f} before any model looks at it.
So a quiet cheater who blends in takes about what one busy honest participant earns per account: about RM{3 * top1:.0f} in four weeks for a person
with three puppets acting like the busiest 1% of honest users. To take more they must act more, and volume is what the model reads best.
"""))
''')

    md("## 18. v6: what to keep")
    code(r'''
display(Markdown(f"""
- **Probation (section 15):** the leak it targets is small on the locked set (RM{base_p[key]:.2f} per RM1,000, RM{leaked.sum():.2f} in all). Holding only new accounts' pet-moment money
  until day 4 gives RM{C[key]:.2f} and pays {C["Honest money paid up to 3 days late (%)"]:.1f}% of honest money late; holding everything gives RM{A[key]:.2f}
  but pays {A["Honest money paid up to 3 days late (%)"]:.0f}% of honest money late. Kept by the rule: {", ".join(kept_names) if kept_names else "none"}.
- **Mimic (section 16):** never seen, v5 stops {u5["Mimic money stopped (%)"]:.0f}% of its money and the volume-free features {u6["Mimic money stopped (%)"]:.0f}%;
  once seen in training, {s5["Mimic money stopped (%)"]:.0f}%. Kept by the rule: {", ".join(kept6_names) if kept6_names else "none"}.
- **Ceiling (section 17):** a cheater who blends in takes about what a busy honest participant earns, RM{top1:.0f} per account in four weeks,
  against RM{wc["Hard ceiling, RM per account per 4 weeks"]:.0f} under the cap alone.
"""))
v6 = {"personas": persona_source,
      "probation": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in pol_point.items()},
      "probation_ci_rm_per_1000": {k: [float(v.loc[key, "low"]), float(v.loc[key, "high"])] for k, v in pol_ci.items()},
      "probation_kept": pol_keep, "burst_limit": BURST_LIMIT, "keep_rule": KEEP,
      "mimic": {f"{k[1]} | {k[0]}": {kk: float(vv) for kk, vv in v[0].items()} for k, v in mim_dec.items()},
      "mimic_ci_rm_per_1000": {f"{k[1]} | {k[0]}": [float(v[1].loc[key, "low"]), float(v[1].loc[key, "high"])] for k, v in mim_dec.items()},
      "mimic_kept": kept6, "quiet_cheater_ceiling": wc}
json.dump(v6, open("verifur_v6_tests.json", "w"), indent=1, default=float)
print("wrote verifur_v6_tests.json")
''')
