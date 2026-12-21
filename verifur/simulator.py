"""VeriFur Kindness attack simulator.

Generates labelled activity logs for a kindness-challenge app: honest participants built from
the Malaysia-Personas-1m dataset, plus six documented cheating strategies. Every action and
every link-open is labelled, so a fraud model can be trained and, more importantly, tested on
attack types it never saw during training.

Outputs (pandas DataFrames):
  accounts  one row per account: persona fields, label ("honest" or attack type), group id
  actions   one row per kindness action (share_pet, pet_moment, myth_quiz, shelter_visit)
  opens     one row per open of a shared pet link
  devices   device_id -> device_type
  networks  net_id -> net_type, state

Everything here is synthetic. No real person, device or network is described.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

HF_PARQUET = ("https://huggingface.co/datasets/Chowkuan/Malaysia-Personas-1m/resolve/"
              "refs%2Fconvert%2Fparquet/default/train/0000.parquet")
PERSONA_COLS = ["persona_id", "age", "sex", "state", "urban_rural", "employment_status", "occupation",
                "digital_savviness", "hobbies_and_interests_list", "primary_language", "num_children"]

ACTION_PRICE_RM = {"share_pet": 0.30, "pet_moment": 0.50, "myth_quiz": 0.20, "shelter_visit": 2.00}
DAILY_CAP_RM = 3.00

STATES = ["Selangor", "W.P. Kuala Lumpur", "Johor", "Pulau Pinang", "Perak", "Sabah", "Sarawak", "Kedah",
          "Negeri Sembilan", "Melaka", "Pahang", "Kelantan", "Terengganu", "Perlis", "W.P. Putrajaya", "W.P. Labuan"]

# Documented cheating strategies. Each entry is a recipe: what the cheater does and the settings used.
ATTACKS = {
    "scripted_bot": dict(
        description="Automated accounts on emulators in data centres, acting at near-regular intervals day "
                    "and night, opening their own share links from other bot instances within seconds.",
        n_accounts=50, interval_min=15, interval_jitter_min=1.5, actions_per_day=(6, 18),
        n_datacenter_nets=4, opens_per_share=(2, 5), open_delay_s=(5, 90), quiz_ms=(700, 1500),
        stealth_rate=0.35),   # share of bots on real-looking phones behind residential proxies
    "click_farm": dict(
        description="Groups of accounts run by paid workers on a handful of phones behind residential "
                    "proxies, opening each other's links during office hours.",
        n_farms=2, accounts_per_farm=25, phones_per_farm=7, nets_per_farm=3, active_hours=(9, 18),
        opens_per_share=(3, 6), open_delay_s=(30, 1200), quiz_ms=(1800, 3200)),
    "self_click": dict(
        description="Real people who behave normally but open their own share links from extra browsers "
                    "on the same network so each share passes the two-opener rule.",
        n_accounts=40, extra_browsers=2, open_delay_s=(60, 600)),
    "recycled_photo": dict(
        description="Accounts posting cropped or filtered copies of viral pet photos or of other users' "
                    "photos as fresh pet moments, with stripped or faked camera data.",
        n_accounts=40, stock_pool=30, max_bit_flips=3, exif_missing_rate=0.3, fake_fresh_exif_rate=0.5),
    "slow_cheater": dict(
        description="Individuals running 3 sock-puppet accounts on 1-2 phones, keeping human-like timing "
                    "and spreading opens of their own links over hours. The hard case.",
        n_people=25, puppets_per_person=3, open_delay_median_h=3.0),
    "ring": dict(
        description="Groups of real people on their own phones who agree to open each other's links, with "
                    "human timing. Only visible through who opens whose links.",
        n_rings=3, accounts_per_ring=10, opens_per_share=(2, 4), open_delay_median_h=1.0),
}

# Added in v6: a cheater who copies honest volumes, so a model that leans on "actions per active day" cannot see it.
MIMIC = dict(
    description="One person running 3 sock-puppet accounts at honest volumes: each puppet on its own phone and SIM, "
                "1-3 actions on an active day like an honest user, real pet photos, human quiz times. The puppets "
                "open each other's links from their own phones, plus the odd real friend. The puppets are worked in "
                "one sitting, answer the daily quiz the same way and sometimes reuse each other's pet photos.",
    n_people=40, puppets_per_person=3, open_delay_median_h=2.0, photo_reuse_rate=0.25, friend_opens_per_share=0.7)
QUIZ_QUESTIONS = 5          # the daily myth quiz has 5 questions, the same for everyone that day
QUIZ_P_WRONG = 0.25         # chance an honest person gets any one question wrong


@dataclass
class SimConfig:
    n_honest: int = 3000
    days: int = 28
    start: str = "2027-02-01"
    seed: int = 42
    attacks: dict = field(default_factory=lambda: {k: dict(v) for k, v in ATTACKS.items()})
    office_share_rate: float = 0.35     # employed honest users who also act on a shared office network
    shared_device_rate: float = 0.03    # honest users sharing a phone with a household member
    honest_self_open_rate: float = 0.08 # honest sharers who open their own link once to check it
    friend_is_user_rate: float = 0.06   # honest opens that come from another VeriFur user's device
    team_open_rate: float = 0.6         # office-team members open a colleague's share (honest look-alike of a ring)
    night_shift_rate: float = 0.05      # honest shift workers active at night
    vpn_rate: float = 0.04              # honest people on a VPN (looks like a hosting network)
    fast_reader_rate: float = 0.05      # honest people who answer the quiz quickly
    live_chat_rate: float = 0.15        # honest people who share into busy group chats: some friends open within a minute
    live_chat_fast_share: float = 0.35  # ... and the share of their friends' opens that come that fast
    pc_emulator_rate: float = 0.01      # honest people who sometimes use a phone emulator on their PC (e.g. for games)


# ---------------------------------------------------------------------------------------------- personas
def load_personas(n: int, source: str | None = None, seed: int = 42) -> pd.DataFrame:
    """Sample n personas from Malaysia-Personas-1m (local parquet path or the Hugging Face URL)."""
    src = source or HF_PARQUET
    df = pd.read_parquet(src, columns=PERSONA_COLS)
    return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)


def stand_in_personas(n: int, seed: int = 42) -> pd.DataFrame:
    """Offline stand-in with the same columns, for smoke tests where Hugging Face is unreachable."""
    rng = np.random.default_rng(seed)
    emp = rng.choice(["Employed (private sector)", "Employed (public sector)", "Self-employed", "Retired",
                      "Unemployed", "Student"], n, p=[.45, .15, .12, .12, .06, .10])
    hobbies = [["badminton", "keeping cats"] if rng.random() < .15 else ["badminton", "K-dramas on Netflix"]
               for _ in range(n)]
    return pd.DataFrame({
        "persona_id": [f"STANDIN-{i:07d}" for i in range(n)],
        "age": np.clip(rng.normal(40, 14, n).astype(int), 18, 85),
        "sex": rng.choice(["Male", "Female"], n),
        "state": rng.choice(STATES, n, p=np.array([22, 9, 12, 6, 8, 8, 8, 6, 4, 3, 5, 5, 4, 1, 1, 1]) / 103),
        "urban_rural": rng.choice(["Urban", "Rural"], n, p=[.78, .22]),
        "employment_status": emp, "occupation": "stand-in",
        "digital_savviness": rng.choice(["High", "Medium", "Low"], n, p=[.35, .45, .2]),
        "hobbies_and_interests_list": hobbies,
        "primary_language": rng.choice(["Bahasa Melayu", "English", "Mandarin", "Tamil"], n),
        "num_children": rng.poisson(1.5, n)})


# ---------------------------------------------------------------------------------------------- engine
class _World:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.qrng = np.random.default_rng(cfg.seed + 7)    # quiz answers (v6): separate stream, v5 world unchanged
        self.t0 = pd.Timestamp(cfg.start)
        self.accounts, self.actions, self.opens = [], [], []
        self.devices, self.networks = {}, {}
        self._n = {"acct": 0, "dev": 0, "net": 0, "act": 0, "open": 0}
        self.honest_meta: dict = {}         # account -> (phone, mobile net, office net or None)
        self.photo_pool: list[tuple] = []   # (timestamp, hash) of honest photos, for recyclers to copy

    # ids
    def _id(self, kind, prefix):
        self._n[kind] += 1
        return f"{prefix}{self._n[kind]:07d}"

    def device(self, dtype):
        d = self._id("dev", "d"); self.devices[d] = dtype; return d

    def network(self, ntype, state):
        n = self._id("net", "n"); self.networks[n] = (ntype, state); return n

    def ts(self, day, hour_float):
        return self.t0 + pd.Timedelta(days=int(day)) + pd.Timedelta(hours=float(hour_float))

    # records
    def add_account(self, persona, label, group=None):
        a = self._id("acct", "a")
        self.accounts.append({"account_id": a, "label": label, "group_id": group, "traits": "",
                              **{k: persona.get(k) for k in PERSONA_COLS if k != "hobbies_and_interests_list"}})
        return a

    def add_action(self, acct, t, atype, dev, net, fraud, **payload):
        aid = self._id("act", "x")
        row = {"action_id": aid, "account_id": acct, "ts": t, "action_type": atype, "device_id": dev,
               "net_id": net, "is_fraud": int(fraud), "photo_hash": np.nan, "photo_age_h": np.nan,
               "exif_missing": np.nan, "pet_prob": np.nan, "quiz_mean_ms": np.nan, "quiz_sd_ms": np.nan,
               "qr_ok": np.nan, "distance_km": np.nan, "quiz_wrong_mask": np.nan}
        row.update(payload)
        self.actions.append(row)
        return aid

    def add_open(self, share_id, t, dev, net):
        self.opens.append({"open_id": self._id("open", "o"), "share_id": share_id, "ts": t,
                           "device_id": dev, "net_id": net})

    # payloads
    def photo(self, rng, fresh=True, exif_missing_rate=0.05):
        h = int(rng.integers(0, 2**63 - 1))
        age = float(rng.lognormal(np.log(0.5), 1.0)) if fresh else float(rng.uniform(30, 900))
        return dict(photo_hash=h, photo_age_h=age, exif_missing=int(rng.random() < exif_missing_rate),
                    pet_prob=float(rng.beta(20, 1.5)))

    @staticmethod
    def flip_bits(h, k, rng):
        for b in rng.choice(63, size=k, replace=False):
            h ^= (1 << int(b))
        return h

    def quiz_mask(self):
        """Which of the day's questions this person got wrong, as a bitmask (one person answers the same way)."""
        return int(sum(1 << q for q in range(QUIZ_QUESTIONS) if self.qrng.random() < QUIZ_P_WRONG))

    def quiz(self, rng, lo=None, hi=None, human=True, mask=None):
        if human:
            ms = rng.lognormal(np.log(5500), 0.45, 5)
        else:
            ms = rng.uniform(lo, hi, 5)
        return dict(quiz_mean_ms=float(ms.mean()), quiz_sd_ms=float(ms.std()),
                    quiz_wrong_mask=self.quiz_mask() if mask is None else int(mask))


def _hour_sampler(employment: str, rng, night_shift=False):
    """Hour-of-day profile by employment: workers peak at lunch and evening, retirees in the morning."""
    e = (employment or "").lower()
    if night_shift:
        mix = [(2, 1.5, .55), (14, 2.0, .45)]
    elif "retired" in e:
        mix = [(9, 1.5, .55), (17, 1.5, .35), (21, 1.0, .10)]
    elif "student" in e or "unemployed" in e:
        mix = [(11, 2.0, .25), (16, 2.0, .30), (22, 1.5, .45)]
    else:
        mix = [(8, 0.7, .15), (13, 0.8, .35), (21, 1.3, .50)]
    def draw():
        r = rng.random(); acc = 0
        for mu, sd, w in mix:
            acc += w
            if r <= acc:
                return float(np.clip(rng.normal(mu, sd), 0, 23.99))
        return float(np.clip(rng.normal(mix[-1][0], mix[-1][1]), 0, 23.99))
    return draw


def _savvy(p):
    s = str(p.get("digital_savviness") or "").lower()
    return 0.9 if "high" in s else 0.25 if "low" in s else 0.55


PET_RE = re.compile(r"\bcat|\bdog|\bpet|kitten|puppy|anjing|kucing", re.I)


def _is_pet_owner(p, rng):
    h = p.get("hobbies_and_interests_list")
    text = " ".join(list(h)) if h is not None and not isinstance(h, str) else str(h or "")
    return bool(PET_RE.search(text)) or rng.random() < 0.10


# ---------------------------------------------------------------------------------------------- honest
def _honest(w: _World, personas: pd.DataFrame):
    cfg, rng = w.cfg, w.rng
    offices = {s: [w.network("office", s) for _ in range(8)] for s in STATES}
    shared_phone = None
    for _, p in personas.iterrows():
        p = p.to_dict()
        acct = w.add_account(p, "honest")
        state = p.get("state") if p.get("state") in STATES else rng.choice(STATES)
        phone_shared = False
        if shared_phone is not None and rng.random() < cfg.shared_device_rate * 10:
            phone, shared_phone, phone_shared = shared_phone, None, True   # household member reuses the same phone
        else:
            phone = w.device("ios" if rng.random() < 0.22 else "android")
            if rng.random() < cfg.shared_device_rate:
                shared_phone = phone
        home = w.network("residential", state)
        mobile = w.network("vpn" if rng.random() < cfg.vpn_rate else "mobile", state)
        office = rng.choice(offices[state]) if ("employed" in str(p.get("employment_status")).lower()
                                                and rng.random() < cfg.office_share_rate) else None
        pc_emu = rng.random() < cfg.pc_emulator_rate
        second = w.device("emulator") if pc_emu else (w.device("desktop") if rng.random() < 0.08 else None)
        live_chat = rng.random() < cfg.live_chat_rate
        savvy, age = _savvy(p), int(p.get("age") or 40)
        p_active = float(np.clip(rng.beta(2, 5) * (0.6 + 0.8 * savvy) * (1.2 if age < 45 else 0.8), 0.03, 0.85))
        owner = _is_pet_owner(p, rng)
        night = rng.random() < cfg.night_shift_rate
        hour = _hour_sampler(p.get("employment_status"), rng, night_shift=night)
        fast = rng.random() < cfg.fast_reader_rate
        join = int(min(rng.geometric(0.15) - 1, cfg.days - 1))
        w.honest_meta[acct] = (phone, mobile, office)
        w.accounts[-1]["traits"] = ",".join(t for t, on in [
            ("office_team", office is not None), ("night_shift", night),
            ("vpn", w.networks[mobile][0] == "vpn"), ("fast_reader", fast), ("shared_phone", phone_shared),
            ("live_chat", live_chat), ("pc_emulator", pc_emu)] if on)
        friends = [(w.device(rng.choice(["android", "ios", "desktop"], p=[.7, .22, .08])),
                    w.network(rng.choice(["residential", "mobile"]),
                              state if rng.random() < 0.85 else rng.choice(STATES)))
                   for _ in range(int(rng.integers(5, 40)))]
        my_photos = []
        for day in range(join, cfg.days):
            weekend = (w.t0 + pd.Timedelta(days=day)).dayofweek >= 5
            if rng.random() > p_active * (1.15 if weekend else 1.0):
                continue
            did_quiz = did_photo = False
            for _ in range(int(rng.integers(1, 4))):
                r = rng.random()
                h = hour()
                dev = second if (second and rng.random() < 0.15) else phone
                net = office if (office and 9 <= h <= 18 and not weekend and rng.random() < 0.7) else \
                    (home if rng.random() < 0.6 else mobile)
                t = w.ts(day, h)
                if owner and r < 0.35 and not did_photo:
                    did_photo = True
                    if my_photos and rng.random() < 0.03:     # honest re-upload of own older photo
                        ph = dict(photo_hash=my_photos[0], photo_age_h=float(rng.uniform(30, 300)),
                                  exif_missing=0, pet_prob=float(rng.beta(20, 1.5)))
                    else:
                        ph = w.photo(rng, fresh=rng.random() > 0.10)
                        my_photos.append(ph["photo_hash"]); w.photo_pool.append((t, ph["photo_hash"]))
                    w.add_action(acct, t, "pet_moment", dev, net, False, **ph)
                elif r < (0.70 if owner else 0.60):
                    sid = w.add_action(acct, t, "share_pet", dev, net, False)
                    lam = 1.0 + 3.0 * savvy
                    for _ in range(int(rng.poisson(lam))):
                        fd, fn = friends[int(rng.integers(len(friends)))]
                        if live_chat and rng.random() < cfg.live_chat_fast_share:
                            delay_h = float(rng.uniform(8, 60)) / 3600      # friend is in the chat right now
                        else:
                            delay_h = min(float(rng.lognormal(np.log(2.0), 1.2)), 72)
                        w.add_open(sid, t + pd.Timedelta(hours=delay_h), fd, fn)
                    if rng.random() < cfg.honest_self_open_rate:
                        w.add_open(sid, t + pd.Timedelta(minutes=float(rng.uniform(1, 30))), dev, net)
                elif r < 0.95 and not did_quiz:
                    did_quiz = True
                    qz = w.quiz(rng, 1100, 2600, human=False) if fast else w.quiz(rng)
                    w.add_action(acct, t, "myth_quiz", dev, net, False, **qz)
                elif r >= 0.95:
                    w.add_action(acct, t, "shelter_visit", dev, mobile, False,
                                 qr_ok=int(rng.random() < 0.97), distance_km=float(rng.exponential(0.3)))
    return offices


def _team_opens(w: _World):
    """Colleagues doing a CSR challenge together open each other's shares: honest, but ring-like."""
    rng, cfg = w.rng, w.cfg
    teams = {}
    for acct, (phone, mobile, office) in w.honest_meta.items():
        if office is not None:
            teams.setdefault(office, []).append(acct)
    acct_team = {a: off for off, m in teams.items() if len(m) >= 3 for a in m}
    for row in list(w.actions):
        if row["action_type"] != "share_pet" or row["account_id"] not in acct_team:
            continue
        if rng.random() > cfg.team_open_rate:
            continue
        mates = [m for m in teams[acct_team[row["account_id"]]] if m != row["account_id"]]
        for m in rng.choice(mates, min(len(mates), int(rng.integers(1, 4))), replace=False):
            phone, mobile, office = w.honest_meta[m]
            delay = min(float(rng.lognormal(np.log(1.5), 1.0)), 48)
            t = row["ts"] + pd.Timedelta(hours=delay)
            w.add_open(row["action_id"], t, phone, office if 9 <= t.hour <= 18 else mobile)


def _friend_users_open(w: _World):
    """A few honest opens come from devices that belong to other VeriFur users (friends who also play)."""
    rng = w.rng
    acts = pd.DataFrame(w.actions)
    honest_dev = acts.loc[acts.is_fraud == 0, ["device_id", "net_id"]].drop_duplicates().values
    for o in w.opens:
        if rng.random() < w.cfg.friend_is_user_rate:
            d, n = honest_dev[int(rng.integers(len(honest_dev)))]
            o["device_id"], o["net_id"] = d, n


# ---------------------------------------------------------------------------------------------- attacks
def _scripted_bot(w, P, personas):
    rng, A = w.rng, w.cfg.attacks["scripted_bot"]
    nets = [w.network("datacenter", rng.choice(STATES)) for _ in range(A["n_datacenter_nets"])]
    proxies = [w.network("residential", rng.choice(["Selangor", "W.P. Kuala Lumpur", "Johor"])) for _ in range(12)]
    bot_openers = [w.device("emulator") for _ in range(30)]
    stealth_openers = [w.device("android") for _ in range(30)]
    for i in range(A["n_accounts"]):
        op = i % len(nets)   # one bot operator per data-centre network
        acct = w.add_account(personas.iloc[int(rng.integers(len(personas)))].to_dict(), "scripted_bot", f"botop{op}")
        stealth = rng.random() < A["stealth_rate"]
        dev, net = (w.device("android"), proxies[int(rng.integers(len(proxies)))]) if stealth else (w.device("emulator"), nets[op])
        openers, open_nets = (stealth_openers, proxies) if stealth else (bot_openers, nets)
        for day in range(int(rng.integers(0, 10)), w.cfg.days):
            n = int(rng.integers(*A["actions_per_day"]))
            h = float(rng.uniform(0, 24))
            for _ in range(n):
                h = (h + (A["interval_min"] + rng.normal(0, A["interval_jitter_min"])) / 60) % 24
                t = w.ts(day, h)
                if rng.random() < 0.65:
                    sid = w.add_action(acct, t, "share_pet", dev, net, True)
                    for _ in range(int(rng.integers(*A["opens_per_share"]))):
                        delay = float(rng.uniform(*A["open_delay_s"])) * (rng.uniform(5, 60) if stealth else 1)
                        w.add_open(sid, t + pd.Timedelta(seconds=delay),
                                   openers[int(rng.integers(len(openers)))], open_nets[int(rng.integers(len(open_nets)))])
                else:
                    w.add_action(acct, t, "myth_quiz", dev, net, True, **w.quiz(rng, *A["quiz_ms"], human=False))


def _click_farm(w, P, personas):
    rng, A = w.rng, w.cfg.attacks["click_farm"]
    for f in range(A["n_farms"]):
        state = rng.choice(["Selangor", "W.P. Kuala Lumpur"])
        phones = [w.device("android") for _ in range(A["phones_per_farm"])]
        nets = [w.network("residential", state) for _ in range(A["nets_per_farm"])]
        accts = [w.add_account(personas.iloc[int(rng.integers(len(personas)))].to_dict(), "click_farm", f"farm{f}")
                 for _ in range(A["accounts_per_farm"])]
        home = {a: (phones[i % len(phones)], nets[i % len(nets)]) for i, a in enumerate(accts)}
        start = int(rng.integers(0, 8))
        for day in range(start, w.cfg.days):
            if (w.t0 + pd.Timedelta(days=day)).dayofweek == 6:
                continue
            for a in accts:
                if rng.random() < 0.25:
                    continue
                dev, net = home[a]
                for _ in range(int(rng.integers(2, 6))):
                    t = w.ts(day, rng.uniform(*A["active_hours"]))
                    if rng.random() < 0.75:
                        sid = w.add_action(a, t, "share_pet", dev, net, True)
                        others = [o for o in accts if o != a]
                        for o in rng.choice(others, int(rng.integers(*A["opens_per_share"])), replace=False):
                            od, on = home[o]
                            w.add_open(sid, t + pd.Timedelta(seconds=float(rng.uniform(*A["open_delay_s"]))), od, on)
                    else:
                        w.add_action(a, t, "myth_quiz", dev, net, True, **w.quiz(rng, *A["quiz_ms"], human=False))


def _self_click(w, P, personas):
    rng, A = w.rng, w.cfg.attacks["self_click"]
    for _ in range(A["n_accounts"]):
        p = personas.iloc[int(rng.integers(len(personas)))].to_dict()
        acct = w.add_account(p, "self_click", None)
        state = p.get("state") if p.get("state") in STATES else rng.choice(STATES)
        phone, home = w.device("android"), w.network("residential", state)
        browsers = [w.device("desktop") for _ in range(A["extra_browsers"])]
        hour = _hour_sampler(p.get("employment_status"), rng)
        for day in range(int(rng.integers(0, 10)), w.cfg.days):
            if rng.random() > 0.55:
                continue
            for _ in range(int(rng.integers(1, 4))):
                t = w.ts(day, hour())
                if rng.random() < 0.75:
                    sid = w.add_action(acct, t, "share_pet", phone, home, True)
                    for b in browsers:
                        w.add_open(sid, t + pd.Timedelta(seconds=float(rng.uniform(*A["open_delay_s"]))), b, home)
                    if rng.random() < 0.3:       # an occasional genuine friend open
                        w.add_open(sid, t + pd.Timedelta(hours=float(rng.lognormal(np.log(2), 1))),
                                   w.device("android"), w.network("mobile", state))
                else:   # their quizzes are genuine
                    w.add_action(acct, t, "myth_quiz", phone, home, False, **w.quiz(rng))


def _recycled_photo(w, P, personas):
    rng, A = w.rng, w.cfg.attacks["recycled_photo"]
    stock = [int(rng.integers(0, 2**63 - 1)) for _ in range(A["stock_pool"])]
    for _ in range(A["n_accounts"]):
        p = personas.iloc[int(rng.integers(len(personas)))].to_dict()
        acct = w.add_account(p, "recycled_photo", None)
        state = p.get("state") if p.get("state") in STATES else rng.choice(STATES)
        phone, net = w.device(rng.choice(["android", "ios"], p=[.8, .2])), w.network("mobile", state)
        hour = _hour_sampler(p.get("employment_status"), rng)
        for day in range(int(rng.integers(0, 10)), w.cfg.days):
            if rng.random() > 0.7:
                continue
            t = w.ts(day, hour())
            earlier = [hh for (tt, hh) in w.photo_pool if tt < t - pd.Timedelta(hours=1)] if rng.random() < 0.4 else []
            pool = earlier or stock          # copy a photo someone already posted, or a viral stock photo
            base = pool[int(rng.integers(len(pool)))]
            h = w.flip_bits(base, int(rng.integers(0, A["max_bit_flips"] + 1)), rng)
            missing = int(rng.random() < A["exif_missing_rate"])
            fake_fresh = rng.random() < A["fake_fresh_exif_rate"]
            age = np.nan if missing else float(rng.lognormal(np.log(0.5), 1.0) if fake_fresh else rng.lognormal(np.log(40), 1.0))
            w.add_action(acct, t, "pet_moment", phone, net, True, photo_hash=h, photo_age_h=age,
                         exif_missing=missing, pet_prob=float(rng.beta(20, 1.5)))
            if rng.random() < 0.5:
                w.add_action(acct, w.ts(day, hour()), "myth_quiz", phone, net, True, **w.quiz(rng))


def _slow_cheater(w, P, personas):
    rng, A = w.rng, w.cfg.attacks["slow_cheater"]
    for g in range(A["n_people"]):
        p = personas.iloc[int(rng.integers(len(personas)))].to_dict()
        state = p.get("state") if p.get("state") in STATES else rng.choice(STATES)
        phones = [w.device("android") for _ in range(int(rng.integers(1, 3)))]
        nets = [w.network("residential", state), w.network("mobile", state)]
        puppets = [w.add_account(p, "slow_cheater", f"slow{g}") for _ in range(A["puppets_per_person"])]
        hour = _hour_sampler(p.get("employment_status"), rng)
        for day in range(int(rng.integers(0, 10)), w.cfg.days):
            day_mask = w.quiz_mask()     # same person, same answers on every puppet that day
            for a in puppets:
                if rng.random() > 0.45:
                    continue
                dev, net = phones[int(rng.integers(len(phones)))], nets[int(rng.integers(len(nets)))]
                t = w.ts(day, hour())
                if rng.random() < 0.7:
                    sid = w.add_action(a, t, "share_pet", dev, net, True)
                    # the other puppets' phones/networks open it, spread over hours
                    for _ in range(int(rng.integers(2, 4))):
                        od, on = phones[int(rng.integers(len(phones)))], nets[int(rng.integers(len(nets)))]
                        delay = min(float(rng.lognormal(np.log(A["open_delay_median_h"]), 0.8)), 48)
                        w.add_open(sid, t + pd.Timedelta(hours=delay), od, on)
                else:
                    w.add_action(a, t, "myth_quiz", dev, net, True, **w.quiz(rng, mask=day_mask))


def _ring(w, P, personas):
    rng, A = w.rng, w.cfg.attacks["ring"]
    for r in range(A["n_rings"]):
        members = []
        for _ in range(A["accounts_per_ring"]):
            p = personas.iloc[int(rng.integers(len(personas)))].to_dict()
            state = p.get("state") if p.get("state") in STATES else rng.choice(STATES)
            a = w.add_account(p, "ring", f"ring{r}")
            members.append((a, w.device(rng.choice(["android", "ios"], p=[.78, .22])),
                            w.network(rng.choice(["residential", "mobile"]), state), _hour_sampler(p.get("employment_status"), rng)))
        for day in range(int(rng.integers(0, 10)), w.cfg.days):
            for a, dev, net, hour in members:
                if rng.random() > 0.5:
                    continue
                t = w.ts(day, hour())
                if rng.random() < 0.8:
                    sid = w.add_action(a, t, "share_pet", dev, net, True)
                    others = [m for m in members if m[0] != a]
                    for k in rng.choice(len(others), int(rng.integers(*A["opens_per_share"])), replace=False):
                        _, od, on, _ = others[int(k)]
                        delay = min(float(rng.lognormal(np.log(A["open_delay_median_h"]), 0.9)), 48)
                        w.add_open(sid, t + pd.Timedelta(hours=delay), od, on)
                else:
                    w.add_action(a, t, "myth_quiz", dev, net, True, **w.quiz(rng))


def _mimic(w, A, personas):
    """v6 attack. Uses its own random stream, so adding it leaves every other account in the world unchanged."""
    rng = np.random.default_rng(w.cfg.seed + 11)
    for g in range(A["n_people"]):
        p = personas.iloc[int(rng.integers(len(personas)))].to_dict()
        state = p.get("state") if p.get("state") in STATES else rng.choice(STATES)
        home = w.network("residential", state)
        hour = _hour_sampler(p.get("employment_status"), rng)
        friends = [(w.device(rng.choice(["android", "ios"], p=[.78, .22])), w.network(rng.choice(["residential", "mobile"]), state))
                   for _ in range(int(rng.integers(4, 12)))]
        start = int(rng.integers(0, 10))
        puppets = []
        for _ in range(A["puppets_per_person"]):
            savvy = rng.choice([0.25, 0.55, 0.9])
            puppets.append(dict(
                acct=w.add_account(personas.iloc[int(rng.integers(len(personas)))].to_dict(), "mimic", f"mimic{g}"),
                phone=w.device("ios" if rng.random() < 0.22 else "android"), mobile=w.network("mobile", state),
                p_active=float(np.clip(rng.beta(2, 5) * (0.6 + 0.8 * savvy) * 1.2, 0.08, 0.6)),
                join=start + int(rng.integers(0, 3)), photos=[]))
        for day in range(start, w.cfg.days):
            weekend = (w.t0 + pd.Timedelta(days=day)).dayofweek >= 5
            on = [pp for pp in puppets if day >= pp["join"] and rng.random() < pp["p_active"] * (1.15 if weekend else 1.0)]
            if not on:
                continue
            h0, day_mask = hour(), w.quiz_mask()          # one sitting, one set of quiz answers
            for k, pp in enumerate(on):
                did_quiz = did_photo = False
                hh = h0 + k * float(rng.uniform(5, 15)) / 60
                for _ in range(int(rng.integers(1, 4))):  # honest volume: 1-3 actions on an active day
                    hh += float(rng.uniform(1, 10)) / 60
                    t = w.ts(day, min(hh, 23.99))
                    net = home if rng.random() < 0.6 else pp["mobile"]
                    r = rng.random()
                    if r < 0.30 and not did_photo:
                        did_photo = True
                        others = [ph for q in puppets if q is not pp for ph in q["photos"]]
                        if others and rng.random() < A["photo_reuse_rate"]:     # crop of another puppet's photo
                            h = w.flip_bits(others[int(rng.integers(len(others)))], int(rng.integers(0, 4)), rng)
                            ph = dict(photo_hash=h, photo_age_h=float(rng.lognormal(np.log(0.5), 1.0)), exif_missing=0,
                                      pet_prob=float(rng.beta(20, 1.5)))
                        else:
                            ph = w.photo(rng)
                            pp["photos"].append(ph["photo_hash"])
                        w.add_action(pp["acct"], t, "pet_moment", pp["phone"], net, True, **ph)
                    elif r < 0.72:
                        sid = w.add_action(pp["acct"], t, "share_pet", pp["phone"], net, True)
                        mates = [q for q in puppets if q is not pp]
                        for q in rng.choice(len(mates), int(rng.integers(1, len(mates) + 1)), replace=False):
                            q = mates[int(q)]
                            delay = min(float(rng.lognormal(np.log(A["open_delay_median_h"]), 1.0)), 48)
                            w.add_open(sid, t + pd.Timedelta(hours=delay), q["phone"], home if rng.random() < 0.6 else q["mobile"])
                        for _ in range(int(rng.poisson(A["friend_opens_per_share"]))):
                            fd, fn = friends[int(rng.integers(len(friends)))]
                            w.add_open(sid, t + pd.Timedelta(hours=min(float(rng.lognormal(np.log(2.0), 1.2)), 72)), fd, fn)
                    elif not did_quiz:
                        did_quiz = True
                        w.add_action(pp["acct"], t, "myth_quiz", pp["phone"], net, True, **w.quiz(rng, mask=day_mask))


ATTACK_FUNCS = {"scripted_bot": _scripted_bot, "click_farm": _click_farm, "self_click": _self_click,
                "recycled_photo": _recycled_photo, "slow_cheater": _slow_cheater, "ring": _ring,
                "mimic": _mimic}


def simulate(personas: pd.DataFrame, cfg: SimConfig | None = None) -> dict[str, pd.DataFrame]:
    """Run the simulation. `personas` must contain PERSONA_COLS; it is reused for attacker identities."""
    cfg = cfg or SimConfig()
    w = _World(cfg)
    _honest(w, personas.iloc[:cfg.n_honest])
    _friend_users_open(w)
    _team_opens(w)
    pool = personas.iloc[cfg.n_honest:] if len(personas) > cfg.n_honest else personas
    for name, fn in ATTACK_FUNCS.items():
        if name in cfg.attacks:
            fn(w, cfg.attacks[name], pool.reset_index(drop=True))
    end = w.t0 + pd.Timedelta(days=cfg.days)
    actions = pd.DataFrame(w.actions)
    actions = actions[actions.ts < end].sort_values("ts").reset_index(drop=True)
    opens = pd.DataFrame(w.opens)
    opens = opens[opens.share_id.isin(actions.action_id) & (opens.ts < end + pd.Timedelta(days=2))]
    opens = opens.sort_values("ts").reset_index(drop=True)
    devices = pd.DataFrame({"device_id": list(w.devices), "device_type": list(w.devices.values())})
    networks = pd.DataFrame([(k, *v) for k, v in w.networks.items()], columns=["net_id", "net_type", "state"])
    accounts = pd.DataFrame(w.accounts)
    accounts = accounts[accounts.account_id.isin(actions.account_id)].reset_index(drop=True)
    return {"accounts": accounts, "actions": actions, "opens": opens, "devices": devices, "networks": networks}


def attack_recipes_markdown(cfg: SimConfig | None = None) -> str:
    cfg = cfg or SimConfig()
    lines = ["| Attack | What the cheater does | Settings |", "| --- | --- | --- |"]
    for k, v in cfg.attacks.items():
        settings = ", ".join(f"{a}={b}" for a, b in v.items() if a != "description")
        lines.append(f"| {k} | {v['description']} | {settings} |")
    return "\n".join(lines)
