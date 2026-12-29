# QC: Predixel Shorts LUNG LIFT and CASTLE LEAK (round 1, full check), 22 Dec 2026 about 06:30 IST

Builds checked: lunglift mp4/json 05:44, upload copy 05:54. castleleak mp4/json 05:48, upload copy 05:58. Contact sheets 05:59. No project files were edited. Frames went to the scratchpad only.
Benchmark: plan/qc_2026-12-17_bellpillow_kayakship.md (K1 and S1 precedents), plan/qc_2026-12-20_dogtug_icebergflip.md (the "Over or under N" ban), and the metadata of the last 10 jsons in out/.

**LUNG LIFT: REJECTED (3 Major, 4 Minor). CASTLE LEAK: REJECTED (4 Major, 2 Minor).**
Critical: 0. Major: L1, C1, C2, plus S1 and S2, which apply to both videos.

## Shared checks
| Check | Grade | Evidence |
|---|---|---|
| qa.py, all 4 files | PASS | ok:true, no FAIL, mix_warnings []. -14.1 LUFS on all 4. True peak -3.8 dBTP (lung) and -4.5 dBTP (castle). Loop change 0.39/0.44 and 0.36/0.42 |
| sound builds / picture builds | PASS (INFO) | lung: level -20.2/-17.8/-14.9 dB, motion 0.79/1.28/2.49. castle: level -22.9/-20.3/-15.6 dB, motion 1.27/1.86/3.02 |
| Upload size under 10 MB | PASS | lunglift 9,537,823 bytes, castleleak 9,477,505 bytes |
| Semicolons | PASS | none in either json (grep count 0). The scene code asserts none in the on-screen text |
| American spelling | PASS | tires, no colour/centre/metre/litre/tyre |
| Brands, logos, characters | PASS | generic purple truck, generic castle. No brand names in the text or tags |
| "no footage, samples or stock media" | PASS | present in both |
| "New How Many? every day." | PASS | present in both |
| Packaging template | **FAIL** | S1 and S2 |

**S1 (Major, both): the prompt and pin are the same template, and they reuse a banned frame.**
- Line 1: "More or less than 200 breaths? Comment your number 👇" and "More or less than 10,000 tacks? Comment your number 👇".
- Pins: "More or less than 200 breaths? 👇" and "More or less than 10,000 tacks? 👇". Each pin repeats its own line 1 word for word.
- This is the binary "Over or under N" frame that was banned on 20 Dec (D2). Fridge, Finger Ball and Pulley Car already used the "More or less" and "Under or over" forms.
- Fix: give each Short its own prompt and pin, with no "more or less", "over or under" or "under or over". For example:
  - Lung Lift line 1: "Five kids, one hose, one monster truck. How many breaths until the back wheels float? 👇". Pin: "Team 100s or Team 1,000s? 🚚"
  - Castle Leak line 1: "The blower fights every new hole. Guess the tack that finally drops the towers 👇". Pin: "Drop your tack count before the towers fold 🏰"

**S2 (Major, both): the code sentence is the same boilerplate in both, and the personal line is missing.**
- Both use "No footage, samples or stock media, coded physics simulation." word for word. This is the same issue as S1 on 17 Dec.
- Rule 12 says no shared boilerplate. Every approved Short since 19 Dec carries its own "Made by Predixel: ..." line (Rubber Train, Snow Roof, Dog Tug, Pulley Car, Finger Ball).
- Fix: write a sentence for each video that still contains "no footage, samples or stock media". For example:
  - Lung Lift: "Made by Predixel: my favorite part is the hose kicking on every big puff. I drew the arena and built the wheezes from plain math, with no footage, samples or stock media."
  - Castle Leak: write a different personal line in the same spirit.

## 1. LUNG LIFT
| Check | Grade | Evidence |
|---|---|---|
| Physics recomputed | PASS | 5,400 x 0.46 x 9.81 = 24,368 N. x 3.3/5.0 = 16,083 N. Bag starts at 152.2 L (pillow volume at h = 4 cm). At 6 + 2.5 cm axle rise, the beam rises 12.9 cm, so h = 16.9 cm, contact 3.193 m2, p = 5,036 Pa. That needs 334.8 breaths, so the answer is 335. Liftoff is at 239.3, so 240. 5.04 kPa is under 6 kPa. Real-world values: about 5,400 kg (12,000 lb) and 66 in tires are typical. Child maximum blowing pressure is about 6-10 kPa, so 6 kPa is reasonable. Every number in the description matches the code docstring |
| Claims supported | PASS | the description names truck mass, rear share, beam, chain, tire squash, bag size, pillow model, breath volume, isothermal air, 6 kPa, the 2.5 cm stop and the 3.5x drawing. Why line: 16,083 N is about 1.8 US tons, so "TONS OF LIFT" holds |
| Answer hidden until 23.0 s | PASS | counter 331 at 22.95 s, 335 from 23.0 s. Title, tags and pin do not give it away |
| Early liftoff (240 breaths, about 20 s) | PASS (fair struggle) | before the reveal the tires rise up to 15.6 px (3.5 x 0.0247 m x 180). No daylight is drawn before d >= 0. At 20.3 and 22.95 s (crop ll_tires) no gap can be read at phone size. It reads as a struggle, not an early answer |
| Middle rule, 3 reactions between 5 and 15 s | **FAIL** | L1 |
| Main object | PASS | truck about 44% of frame height, moving on frame 0 (QA 2.26 vs 1.53) |
| Question line | PASS | "HOW MANY BREATHS TO LIFT THIS TRUCK?" (7 words), 2 lines, top edge below the 8% line (154 px) |
| One question, one counter | PASS | yes |
| Safe zones | PASS / Minor | the text is centered at x = 475, clear of the right 12%. Kids, hose and pump reach the bottom 20% line but are not essential. See L3 |
| Reveal, why line, end card, loop | PASS | 335 at 23.0 s, "A WEAK PUSH ON A HUGE BAG / ADDS UP TO TONS OF LIFT", "NAILED IT? KEEP YOUR STREAK", "1 BREATH" again at 24.15 s, length 24.2 s |
| Title | PASS / Minor | Title Case, names the giant, not the "X After X… When Will" shape. See L4 |

**L1 (Major): the truck does not visibly react between 5 and 15 s.**
- I tracked the vertical offset of a profile at x = 540-640 at 15 fps (4.5 to 15.5 s).
- The bob spikes against the slow zoom drift are about 10 px at 5.4 s, 11 px at 7.7 s, 11 px at 9.8 s and 13 px at 11.7 s. There is no clear spike at 13.4 s. Only at 15.1 s does a spike reach about 27 px.
- On a 1920 px frame that is 0.6% of the height, about 4 pt on a phone. The real rise from 5 to 15 s is about 20 px, spread over 10 s.
- The contact sheet frames at 5, 5.7, 6.5, 7.9, 9, 10, 12, 13.7 and 15 s show the same pose. Only the kid count and the counter change.
- This is the same failure as Kayak Ship K1 (about 10 px roll = FAIL).
- Fix: each puff batch (PUFFS at 5.3, 7.6, 9.7, 11.6, 13.4 s) needs a clear reaction of at least 40 px. Options, combined:
  - a rear bounce of 35-50 px (bob gain 22 raised to about 70)
  - a roll of 2.5-4 degrees
  - the bag swelling visibly with each puff (pulse on the bag thickness)
  - the tire sidewall bulge visibly shrinking in steps (bulge 0.55 x squash, raised to about 1.2)
  - a dust puff at the tire contact
- Keep the honest rise curve. The extra motion is for show, which the description already says. Then re-measure, aiming for at least 3 reactions of 35 px or more between 5 and 15 s.

**L2 (Minor): the reveal gap is faint.** After 23.0 s the daylight strip under the tires is about 25 px tall and pale yellow on tan dirt (zones frame 23.5 s). Fix: hold the lift extra at 1.0 x GAP instead of 0.6, raise the daylight alpha cap from 0.9 x 0.06 x lift to full, and add a dark contact shadow line under each tire that lifts away.

**L3 (Minor): the kids are cut off at the left frame edge from about 12 s** (sheet 12-22.95 s, zones 21.5 s). Fix: move the kid queue right, or space it tighter, so the fifth kid stays at x >= 20 px.

**L4 (Minor): the title shape "How Many X to Y a Z?" matches Bell Pillow and Boulder Stop.** It is acceptable, but do not schedule it next to either of them.

**L5 (Minor): "LIFT THIS TRUCK" means the rear wheels clearing 1 inch.** The description explains it. Optional on screen: "HOW MANY BREATHS TO LIFT THESE WHEELS?" (7 words).

## 2. CASTLE LEAK
| Check | Grade | Evidence |
|---|---|---|
| Physics recomputed | PASS | p(0) = 402.9 Pa. At 200 Pa: blower 0.36 m3/s, leak per m2 = 0.61 x sqrt(400/1.2) = 11.14 m/s, so the area needed is 0.03232 m2. Minus 0.017 = 0.015325 m2. Divided by 0.785 mm2 = 19,511.9, so the answer is 19,512. About 950 CFM for a 1 hp bounce-house blower is typical. The 1,000 Pa shutoff and the 200 Pa minimum are labelled as assumed. Every number in the description matches the docstring |
| Why line | **FAIL** | C1 |
| Answer hidden | PASS | 19,283 at 22.95 s (98.8%), 19,512 from 23.0 s. The towers lean hard but stand, which is a fair struggle |
| Middle rule | PASS | the towers droop and lean visibly at 5.7, 7.9, 10, 12 and 13.7 s, the walls sag and the roof wrinkles (sheet) |
| Main object | PASS | castle about 36% of frame height, falling tacks on frame 0 (QA 2.02) |
| Question line | PASS | "HOW MANY THUMBTACKS TO FLATTEN THIS CASTLE?" (7 words), below the 8% line |
| Safe zones | Minor | C3 |
| Reveal, end card, loop | PASS | towers fold at 23.0-23.7 s, "CLOSE GUESS? THAT'S +1 STREAK", "1 TACK" again at 24.15 s |
| Title | **FAIL** | C2 |

**C1 (Major): the why line is physically false.**
- On screen: "THOUSANDS OF TINY HOLES / LEAK MORE THAN THE BLOWER".
- At the answer, the holes carry 0.171 m3/s, which is 47% of the blower's 0.36 m3/s, and less than the seams (0.189 m3/s). In this steady model the total leak always equals the blower flow.
- The holes never leak more than the blower. What they do is add up to 0.0153 m2, one round hole about 14 cm (5.5 in) across, which drags the pressure under 200 Pa.
- Fix, for example: "19,512 TINY HOLES ADD UP" / "TO ONE 5.5 INCH HOLE", or "ALL THE TINY HOLES ADD UP" / "TO A HOLE AS BIG AS THE SEAMS". Each line must fit the 790 px width.

**C2 (Major): the title copies Beaver Oak's shape.**
- "Thumbtacks vs a Bouncy Castle: How Many Until It Falls?" against "Beavers vs a Giant Oak… How Many Bites Until It Falls?" (and "Rubber Bands vs a 50-Ton Steam Train…").
- The same "[small things] vs a [giant] … How Many Until It Falls?" form is a template, under rules 1 and 11.
- Fix: use a new shape that does not hint at the count. For example, "How Many Thumbtack Holes Can a Bouncy Castle Blower Beat?" or "A Bouncy Castle Blower vs a Rain of Thumbtacks". Do not use "X vs a Y… How Many/When Does".

**C3 (Minor): the right tower and the blower sit in the right 12%, and the towers leave the frame.**
- The blower wheel is at about x 900-1000 throughout.
- From 20.3 s the right tower leans past x = 950, and at 22.95-23.7 s its tip is cut at the right frame edge. The left tower is also cut at the left edge at 20.3 and 23.4-23.7 s (zones.png).
- This is not text, so it does not block release, but the fall happens under YouTube's right-side buttons.
- Fix: shift XC from 470 to about 440, and limit the outward lean so the tower tip stays at x <= 1000. Or scale the castle to 0.92.

**C4 (Minor): the end card glyph.** At phone size, "THAT'S +1 STREAK" reads like "-1" (the plus is thin, see tops.png). Fix: write "ONE MORE FOR YOUR STREAK", or thicken the "+".

## Checklist grades
A2 PASS (figures match the code and real values), A4 FAIL (C1 claim), B9 PASS (spelling, no semicolons), C15/C17 PASS (finish matches earlier approved Shorts), D29 PASS (1080x1920, sharp text), E33 PASS (no overlap), G rules: content rule 1/11 FAIL (S1, S2, C2), rule 2 PASS, rule 3 PASS, rule 4 PASS text / Minor objects, rule 9 PASS, rule 10 PASS, rule 12 FAIL (S2), rule 13 PASS. Middle rule: Lung FAIL (L1), Castle PASS.

## Re-inspection scope (round 2)
Only the changes: Lung puff reactions (re-measure 5-15 s), the Castle why line and title, both line 1s, pins and code sentences. Plus qa.py on all 4 re-rendered files and the upload sizes.

---

# Round 2 (final), 22 Dec 2026 about 06:35 IST: only the changes plus file-level checks

Builds checked:
- lunglift: mp4/json 06:14, upload copy 06:17
- castleleak: mp4/json 06:21, upload copy 06:24
- scenes edited at 06:11

**LUNG LIFT: APPROVED (0 Critical, 0 Major). CASTLE LEAK: APPROVED (0 Critical, 0 Major).**

| Item | Grade | Evidence |
|---|---|---|
| L1, Lung Lift reactions from 5 to 15 s | PASS | Measured from the video: vertical profile tracking at x 540-640, 15 fps, against the slow zoom drift. Rises of 31 px at 5.4 s, 32 px at 7.7 s, 35 px at 9.8 s, 34+ px at 11.7 s, 32+ px at 13.5 s and 33+ px at 15.1 s (the + values hit the ±60 px search limit). Peak-to-trough is 42-64 px. Six reactions, each above the 35 px target or within a pixel of it. This matches the builder's 29-38 / 42-53 px figures. QA first-third motion rose from 0.79 to 1.45 |
| L2, reveal gap and contact shadow | PASS | At 23.5 s a pale daylight strip and a dark shadow line show under both rear tires (qc2/b.png). At 22.95 s the tires still sit on the dirt, with no daylight (qc2/a.png) |
| L3, kid queue | PASS | All five kids are fully in frame at 22.95 s. The leftmost kid starts at about x 5 (qc2/a.png) |
| C1, why line | PASS | "19,512 TINY HOLES ADD UP / TO ONE 5.5 INCH HOLE". Check: 19,512 x 0.785 mm2 = 0.01532 m2, which is a circle of 13.97 cm = 5.50 in |
| C4, end line | PASS | "ONE MORE FOR YOUR STREAK", readable |
| C2, title | PASS | "How Many Thumbtack Holes Can a Bouncy Castle Blower Beat?" Title Case, names the giant. It is not the "vs a … Until It Falls" shape or the "X After X… When Will" shape, and it gives no hint of the answer |
| C3, right 12% and frame | PASS | XC is now 452. At 20.3 and 22.95 s the right tower and the blower wheel stay left of x 950 (qc2/c1.png, c3.png). The fold at 23.4-23.7 s stays in frame |
| S1, line 1 and pins | PASS | Lung: "Five kids, one hose, one monster truck. How many breaths until the back wheels float? 👇" / pin "Lock in your breath count before the wheels float 🚚". Castle: "The blower fights back against every new hole. Guess the tack that finally drops the towers 👇" / pin "Hundreds, thousands or tens of thousands? Pick before the towers fold 🏰". Neither uses "more or less" or "over or under", and neither pin repeats its line 1 |
| S2, personal lines | PASS | Each video now has its own "Made by Predixel: my favorite part is …" sentence. Both contain "no footage, samples or stock media" |
| Semicolons, spelling | PASS | none in either json. American spelling ("favorite", "tires") |
| Answer hidden | PASS | last counts before the reveal: 331 and 19,302 (json). Frames show 331 and 19,283 at 22.95 s, and 335 / 19,512 from 23.0 s |
| qa.py, all 4 files | PASS | ok:true, failed [], mix_warnings []. -14.1 LUFS. True peak -3.8 dBTP (lung) and -4.5 dBTP (castle). Loop change 0.39/0.45 and 0.36/0.39. The "builds" checks are INFO |
| Upload size | PASS | lunglift 9,550,260 bytes, castleleak 9,480,221 bytes |

## Open Minor findings (do not block)
- **R2-1 (both):** for about 0.1 s at 23.0-23.15 s the outgoing question line ghosts behind the new why line during the cross-fade (qc2/c2.png, castle at 23.1 s). Optional fix: fade the question out over 0.1 s before the why line fades in.
- **R2-2 (Castle):** the left tower's outer edge touches the left frame edge at about 18-23 s (sheet frames 18 s and 20.3 s). The left edge is not a restricted zone. Optional fix: limit the left lean by about 15 px.
- **L4 (Lung):** the title shape "How Many X to Y a Z?" matches Bell Pillow and Boulder Stop. Do not schedule it next to them.
- **L5 (Lung, optional):** the on-screen "LIFT THIS TRUCK" means the rear wheels clearing 1 inch. The description now says "until the back wheels float", which is enough.
- **Castle pin:** it uses a 10x ladder ("Hundreds, thousands or tens of thousands?"). That is fine once, but the next two uploads should not use a ladder.
