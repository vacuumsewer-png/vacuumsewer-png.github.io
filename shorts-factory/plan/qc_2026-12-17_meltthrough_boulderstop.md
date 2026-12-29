# QC: Predixel Shorts MELT THROUGH and BOULDER STOP (full check, new builds), 17 Dec 2026

Both Shorts are **REJECTED**, each with 1 Major. QA, the audio, the loop and file sizes pass on both. Boulder Stop's physics is correct.

Builds checked: out/meltthrough_seed1.mp4 (06:39) and upload copy (06:40), out/boulderstop_seed1.mp4 (06:37) and upload copy (06:41), both JSONs and both scene files. Benchmarks: PLAYBOOK.md rules 1-13 and inventory, research/weekly/2026-12-13.md, plan/mechanics.md TRIES, plan/qc_2026-12-14_hairhang_pigeontip.md. No project files edited. Temp frames deleted.

## 1. MELT THROUGH (TRIES): REJECTED (1 Major, 4 Minor)

| Check | Grade | Evidence |
|---|---|---|
| qa.py, both files | PASS | all PASS, -14.1 LUFS, TP -3.4 dBTP, loop change 0.47 / 0.51 |
| Upload copy under 10 MB | PASS | 9,519,567 bytes |
| Fit arithmetic | PASS | (s-r)x1.414+r = 34.94, 32.39, 29.85, 27.30, 24.75 cm. Try 4 misses by 2.3 cm, try 5 clears by 2.5 mm. Try 5 mass 73.9 kg recomputed (45.2^2 - 0.858x17.4^2) x 45.2 x 0.917 = 73.9 kg |
| Physics model behind the answer | **FAIL** | see M1 |
| Frame 0 under strain, motion | PASS | block sliding at the hole, first hit 0.55 s, QA motion 9.13 |
| 3 reactions between 5 and 15 s | PASS | hit + debris + red hole ring at 6.16 and 11.78 s, winch pull-backs, rebound, mass ticking down, puddle growing |
| One question line (8 words max) + one counter | PASS | "WHICH TRY FITS THROUGH THE HOLE?" (6 words). One TRY box with the kg sub-line |
| No spoiler before 23 s | PASS | TRY 5 appears at about 21.7 s, the fit is only shown at 23.0 s |
| Answer 22-23 s, tail, clean loop | PASS | fits at 23.0 s, ends 24.1 s, crossfade back to TRY 1 |
| Why line | Minor fail | present, but readable only about 0.4 s (m1) |
| Audio | PASS | spectrogram: clear hit transients at every try, riser into 23 s. Level by third -21.9 / -20.0 / -15.3 dB, no clipping |
| Text readable, no overlap or cut-off | PASS | contact sheet 0-24 s |
| Safe zones | Minor fail | question spans about x 90-990 px, right 12% starts at 950 px (m3, same as approved Shorts) |
| Title | PASS | "The Ice Block Keeps Missing the Hole… Which Try Fits?" Title Case, names the object, no answer |
| Description, pin, tags | PASS with Minor | line 1 one-tap "Comment 3, 4, 5 or 6", "Made by Predixel" line, Tomorrow line, hashtags last, no semicolons, spelling OK, no "5" spoiler. Tomorrow line see m2 |
| Monetization / template | PASS | first TRIES Short, new mechanic, prompt wording unique in out/*.json |

**M1 (Major): the two numbers that decide "Try 5" have no source, and one breaks energy and contact geometry.**
- The edge radius grows from 1 cm to 17.4 cm = 4 hits x 1.5 cm (crush) + 4 waits x 2.6 cm (melt). Description: "Every hit crushes about 1.5 cm off the edges" and "rounds the edges off by another 2.6 cm".
- Crush: the try-2 hit carries 0.5 x 105.6 kg x 1.74^2 = 160 J. Rounding 4 edges 48.8 cm long from r 5.1 to 6.6 cm removes about 735 cm3 of ice (the screen shows 105.6 to 104.9 kg). Crushing ice takes at least about 1 MJ/m3 (compressive strength 5-25 MPa), so about 0.7 kJ or more, 4x or more the energy available. Also only the 4 front corners touch the rim of a round hole, so a hit cannot round the full length of the edges.
- Melt: uniform melting of 6 mm per face rounds a sharp edge by 6 mm, not 2.6 cm. 2.6 cm needs about 3x the heat flux at the edges than on the faces, and no source or model in the scene supports that.
- The answer depends on both. Without the crush, the same model gives Try 7, not Try 5.
- The why line "CORNERS AND EDGES MELT FASTEST" leaves out the crushing, which makes up 37% of the rounding.
- **Fix:** make the rounding come from a stated, defensible model, then re-gate the try count. Either (a) remove the full-length crush (front-corner chips only, with no effect on fit) and use a sourced edge/corner melt factor with longer waits, or (b) keep the numbers but call them the model's assumptions in the description ("In this model each hit …"), and limit the crush to what 160 J can do (about 0.1-0.2 L). Make the why line match the cause that is really shown.

**Minors**
- **m1:** the why line is fully visible only from about 23.3 to 23.65 s (frames 23.35/23.5 full, 23.65 fading, 23.8 question back). That is too short for 5 words. Fix: fade it in at 23.0 s together with the gold TRY 5 so it holds about 0.8 s, and keep the tail at 1.1 s or less.
- **m2:** "New How Many? every day. Tomorrow: a new giant against a crowd of tiny things." is a near copy of Pigeon Tip's line ("a new giant thing against a crowd of small ones"), does not name the next question (weekly rule 5: "Tomorrow: [next question]"), and calls a "Which try?" Short a "How Many?". Fix: name the real next scheduled question, for example "Tomorrow: How many tennis balls to stop a rolling boulder?" if Boulder Stop follows.
- **m3:** the question ends about 40 px inside the right 12% zone (fit width 900 centered at 540). Approved Shorts have the same layout. Fix (optional): _fit maxw 820.
- **m4:** the description gives all model numbers (50 cm hole, 1.5 cm, 6 mm, 2.6 cm), so the answer can be computed. Same as the Hair Hang precedent. Not counted.

## 2. BOULDER STOP (SCALE): REJECTED (1 Major, 3 Minor)

| Check | Grade | Evidence |
|---|---|---|
| qa.py, both files | PASS | all PASS, -14.0 LUFS, TP -3.5 dBTP, loop change 0.31 / 0.46 |
| Upload copy under 10 MB | PASS | 9,399,264 bytes |
| Answer | PASS | 1.4 x 11,310 / (0.057 x 1.6) x ln(35/30) = 173,618 x 0.15415 = 26,762.8, rounded up to 26,763. JSON, screen and code agree |
| Inputs and 1.4 factor | PASS | sphere 4/3 x pi x 1^3 x 2,700 = 11,310 kg (24,934 lb). L about the contact point = (2/5+1) M v R, so dv = -J/(1.4 M). Checked that road friction can supply the 0.29 J tangential impulse (it needs about 12 microseconds of mu M g, the ball contact time is about 4 ms). e = 0.6 at 35 m/s, 30 m/s ball machines and 5 m/s = 11 mph, 30 m/s = 67 mph are all reasonable. "40% harder than sliding" is correct |
| Frame 0, motion | PASS | rolling boulder with cracks, counter 1, QA motion 5.05 |
| 3 reactions between 5 and 15 s | PASS | volleys at 6.2, 7.8, 9.3, 10.7, 12.0, 13.2, 14.3 s, each with jolt/shudder, hop, impact flash |
| One question line + one counter | PASS | "HOW MANY BALLS TO STOP THIS BOULDER?" (7 words), one counter |
| No spoiler before 23 s | PASS | 21,481 at 22.6 s, 24,441 at 22.9 s, 26,763 gold from 23.0 s |
| Answer timing, loop | PASS | reveal 23.0 s, ends 24.07 s, clean crossfade to "1 BALL" |
| Why line | Minor fail | "ITS SPIN FIGHTS BACK: 40% MORE BALLS" is true, but readable only about 0.3 s (b2) |
| Audio | PASS | dense thwock onsets throughout, riser into 23 s, level by third -22.7 / -20.3 / -15.4 dB, no clipping |
| Text readable, overlap | PASS | contact sheet 0-24 s |
| Safe zones | Minor | question about x 90-990 px, same as m3 |
| Title | PASS | "How Many Tennis Balls to Stop a Rolling Boulder?" Title Case, names the giant, no answer. Alternates shape with Melt Through |
| Description line 1 | **FAIL** | see B1 |
| Other packaging | PASS with Minor | "Made by Predixel" line, Tomorrow line (vague, b3), hashtags last, no semicolons, American spelling, pin "Under or over 10,000 balls?" has no spoiler, tags have no answer |
| Monetization / template | FAIL via B1 | mechanic is new (angular momentum), visuals are their own |

**B1 (Major): line 1 is not a one-tap prompt and reuses templated wording.**
- "How many tennis balls does it take to stop it? Comment your guess 👇". "It" has no antecedent (the boulder is only named in line 2).
- "Comment your guess" is open text, not one tap, and appears word for word in 5 other descriptions (applescale_3d, bathtub, beachball, marblepool, safedrag_3d). The 7 and 14 Dec QCs rejected this pattern.
- **Fix:** for example "How many tennis balls stop a rolling 11-ton boulder? Pick 3,000, 30,000 or 300,000 👇". Keep it different from the pin's "Under or over 10,000".

**Minors**
- **b1:** chips fly and cracks grow on granite from tennis-ball hits (code lines 5, 155-158, 476, frames 6.3 / 21.8 / 22.9 s). This hints at damage, but the stated physics is pure bounce. Fix: swap the chips for dust puffs and keep the cracks static.
- **b2:** the why line is full only about 23.35-23.6 s (fading at 23.65). Fix as in m1.
- **b3:** "Tomorrow: a fresh giant and a new tiny hero." does not name the next question. Fix: use the real next title.
- No ball machines are ever on screen, but the description says "Ball machines fire". Acceptable, since the balls come in from the right. Optional: show one machine in the first second.

## Scheduling note
The two Shorts have the same length (24.1 s), reveal (23.0 s) and question position, but a different counter position, end card and family. They may run next to each other. Do not put Melt Through straight after another tension title (Hamster Beam, Pigeon Tip).

## Re-inspection
Re-check only the changes: the Melt Through model, the answer, the description and the why timing, Boulder Stop's line 1 and any visual change. Re-run qa.py on all four files and the upload sizes.

---

# Round 2 (final), 17 Dec 2026 about 07:05 IST: only the changes plus file-level checks

Builds: meltthrough mp4/json 06:52, upload 06:54. boulderstop mp4/json 06:53, upload 06:56.

**MELT THROUGH: APPROVED, but only if it is published before Boulder Stop. BOULDER STOP: REJECTED (1 Major, a one-line fix).**

## File-level checks
- qa.py: all 4 files are ok:true with no FAIL lines. Loudness is -14.1 / -14.0 LUFS, true peak -3.4 / -3.5 dBTP. Loop change is 0.47 / 0.51 for Melt Through and 0.32 / 0.44 for Boulder Stop.
- Upload sizes: Melt Through 9,519,391 bytes, Boulder Stop 9,432,964 bytes. Both under 10 MB: PASS.
- No semicolons. Title Case is unchanged. Tags and pins have no spoilers.

## Melt Through changes
- **M1 fixed: PASS.**
  - Face melt: 1.1 kW/m2 x 3,960 s / (917 x 334,000) = 1.42 cm. The model uses 1.3 cm.
  - Edges at twice the face rate: the apex recedes 2.6 cm, so the radius grows by 2.6 - 1.3 x 1.414 = 0.76 / 0.414 = 1.84 cm. This is stated as a model simplification.
  - Fit test recomputed: (23.7 - 2.84) x 1.414 + 2.84 = 32.34, then 29.74, 27.14 (miss by 2.1 cm), and (19.8 - 8.35) x 1.414 + 8.35 = 24.54 cm, so it fits. Answer TRY 5 holds.
  - Mass: (39.6^2 - 0.858 x 8.35^2) x 39.6 x 0.917 = 54.8 kg, minus 0.50 kg of chips (0.159 + 0.135 + 0.113 + 0.094) = 54.3 kg. Matches the screen.
  - Chips: 160 J / 1 MJ/m3 = 160 cm3 = 0.15 kg. Matches.
- **Why line: PASS.** "EDGES MELT TWICE AS FAST" is visible from 23.2 to about 23.85 s, and the loop returns at 24.05 s.
- **Line 1: PASS.** "Pick 2, 3, 4, 5 or 6 👇".
- **Question width: PASS.** It ends at about x 952 px.
- **Debris: PASS.** The chips are smaller.
- **Strip 22.5-24.05 s: PASS.** Nothing overlaps.
- **Tomorrow line:** "Tomorrow: How many tennis balls to stop a rolling boulder?" is true only if Boulder Stop is published next.
- Minor (not blocking): 1.1 kW/m2 on every face, the bottom face included, is generous for sun plus warm air. It is labelled "In this model", so it is acceptable.

## Boulder Stop changes
- **Line 1: PASS.** "How many tennis balls stop a rolling 12-ton boulder? Pick 3,000, 30,000 or 300,000 👇". 11,310 kg = 24,934 lb = 12.5 US tons, so "12-ton" is correct for a US audience. It is one tap and new wording.
- **Visuals: PASS.**
  - Dust puffs replace the chips.
  - The cracks are static: the same pattern at 0.2, 9.4, 14.4 and 21.8 s.
  - The why line "ITS SPIN FIGHTS BACK: 40% MORE BALLS" is visible from 23.2 to 23.6 s and beyond, and "1 BALL" is back at 23.95 s.
  - The question ends at about x 945 px.
  - "We fire" reads cleanly.
- **R2-1 (Major): the two Tomorrow lines point at each other again** (same as finding S1 on 14 Dec).
  - Melt Through says "Tomorrow: How many tennis balls to stop a rolling boulder?".
  - Boulder Stop says "Tomorrow: Which try gets the ice block through the hole?".
  - Whatever the order, one of the two lines is false.
  - **Fix:** publish Melt Through first, and change Boulder Stop's line to the Short that is really scheduled after it. That is the only change needed. If Boulder Stop goes first instead, change Melt Through's line, and this verdict swaps.

Verdict: one more round is not allowed. Melt Through can go out as the earlier of the two. Boulder Stop goes out only after the one Tomorrow line is corrected. That is a text-only edit in Studio or the JSON, with no re-render.
