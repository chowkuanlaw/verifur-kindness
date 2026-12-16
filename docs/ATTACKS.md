# Attack recipes

The six cheating strategies the simulator generates, and their settings. All synthetic.

| Attack | What the cheater does | Settings |
| --- | --- | --- |
| scripted_bot | Automated accounts on emulators in data centres, acting at near-regular intervals day and night, opening their own share links from other bot instances within seconds. | n_accounts=50, interval_min=15, interval_jitter_min=1.5, actions_per_day=(6, 18), n_datacenter_nets=4, opens_per_share=(2, 5), open_delay_s=(5, 90), quiz_ms=(700, 1500), stealth_rate=0.35 |
| click_farm | Groups of accounts run by paid workers on a handful of phones behind residential proxies, opening each other's links during office hours. | n_farms=2, accounts_per_farm=25, phones_per_farm=7, nets_per_farm=3, active_hours=(9, 18), opens_per_share=(3, 6), open_delay_s=(30, 1200), quiz_ms=(1800, 3200) |
| self_click | Real people who behave normally but open their own share links from extra browsers on the same network so each share passes the two-opener rule. | n_accounts=40, extra_browsers=2, open_delay_s=(60, 600) |
| recycled_photo | Accounts posting cropped or filtered copies of viral pet photos or of other users' photos as fresh pet moments, with stripped or faked camera data. | n_accounts=40, stock_pool=30, max_bit_flips=3, exif_missing_rate=0.3, fake_fresh_exif_rate=0.5 |
| slow_cheater | Individuals running 3 sock-puppet accounts on 1-2 phones, keeping human-like timing and spreading opens of their own links over hours. The hard case. | n_people=25, puppets_per_person=3, open_delay_median_h=3.0 |
| ring | Groups of real people on their own phones who agree to open each other's links, with human timing. Only visible through who opens whose links. | n_rings=3, accounts_per_ring=10, opens_per_share=(2, 4), open_delay_median_h=1.0 |

## Honest look-alikes

The honest side deliberately includes people who look suspicious: office teams who open each other's links (like a ring, but on a shared office network), night-shift workers, VPN users, fast quiz readers and households sharing one phone.
