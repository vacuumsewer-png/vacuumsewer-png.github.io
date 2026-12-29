# QC: Predixel Shorts BELL PILLOW and KAYAK SHIP (round 1, full check), 17 Dec 2026 about 07:35 IST

Builds: bellpillow mp4/json 07:21, upload 07:22. kayakship mp4/json 07:20, upload 07:23. Planned slots: 18 Dec 12:00 ET (Bell Pillow) and 19:00 ET (Kayak Ship), right after Melt Through. No project files edited. Temp frames deleted.

**BELL PILLOW: REJECTED (1 Major + 1 shared Major). KAYAK SHIP: REJECTED (2 Major + 1 shared Major).**

## Shared checks (both Shorts)
| Check | Grade | Evidence |
|---|---|---|
| qa.py, all 4 files | PASS | ok:true, no FAIL. -14.0 LUFS. TP -5.6 (bell) and -4.6 (kayak) dBTP. Loop change 0.24 / 0.30 and 0.26 / 0.39 |
| Upload size under 10 MB | PASS | bellpillow 9,525,767 bytes, kayakship 9,533,694 bytes |
| Audio | PASS | spectrograms build into 23 s, level by third -24.2 / -17.8 / -13.9 and -22.2 / -19.1 / -14.0 dB, no clipping. Bell has a short deliberate hush just before the landing |
| Titles | PASS | Title Case, each names its giant, no answer. The shapes alternate after Melt Through |
| Semicolons, spelling | PASS | none, American spelling |
| Packaging template | **FAIL** | see S1 |
| Tomorrow line | Minor fail | see S2 |

**S1 (Major, both): the prompts, pins and code sentences are templated again** (same as S3 on 14 Dec).
- Line 1, four uploads in a row: Melt Through "Pick 2, 3, 4, 5 or 6", Boulder Stop "Pick 3,000, 30,000 or 300,000", Bell Pillow "Pick 50, 500 or 5,000", Kayak Ship "Pick 300, 3,000 or 30,000". All four use the same "How many …? Pick a 10x ladder 👇" pattern.
- Pins: "Will 100 pillows be enough? Yes or no 🔔" and "Will 1,000 kayakers be enough? Yes or no 🛶" are word for word the same except the noun.
- The code sentences are the same frame: "The town, the bell and every flump are drawn and synthesized in code, no footage or recorded sound." and "The ship, the kayaks and every splash are drawn and synthesized in code, no footage or recordings."
- These two go out on the same day.
- **Fix:** give each Short its own prompt shape, pin and code sentence. For example, Bell Pillow line 1 "Would a single bed of pillows save the bell, or does it need a whole store? Guess the count 👇" with pin "Under 300 pillows or over? 🔔". Kayak Ship line 1 "Tow lines on, paddles in: how big does the kayak crowd get before the ship lets go? 👇" with pin "Team 1,000 or team 10,000? 🛶". Reword one of the two "drawn and synthesized in code" sentences completely.

**S2 (Minor, both): no "Tomorrow" line.** Both end with only "New How Many? every day.". Fix: Bell Pillow (12:00) "Tonight: How many kayakers pull a cruise ship off its dock?". Kayak Ship: name the next scheduled Short.

**X1 (Major, cross-file, Melt Through): its approved description becomes false with this schedule.**
- It says "Tomorrow: How many tennis balls to stop a rolling boulder?", but Bell Pillow follows it.
- **Fix:** before upload, change the line to "Tomorrow: How many pillows to catch a falling church bell?". This is a text-only change.

## 1. BELL PILLOW
| Check | Grade | Evidence |
|---|---|---|
| Answer | PASS | F = 4,000 x 0.375 x 8 = 12,000 N, mg = 10,300 N. n = 24: fall 0.4 m, stroke 10,300 x 0.4 / 1,700 = 2.42 m, within 2.88 m. n = 23: 3.33 m needed vs 2.76 m. 24 x 8 = 192. Impact speed 2.80 m/s. 180 J per pillow is correct. 4 kPa is labelled "In this model" |
| Frame 0, motion | PASS | swinging bell, zoom, QA motion 3.91 |
| 3 reactions between 5 and 15 s | PASS (weak) | gust lurches at 5.8, 7.3, 8.7, 10.0, 11.2, 12.3, 13.4, 14.4 s with sway, bob and clapper ring. The bell is about 15% of frame height after the pull-back (minor) |
| One question line + one counter | PASS | "HOW MANY PILLOWS TO CATCH THIS BELL?" (7 words) |
| No spoiler before 23 s | **FAIL** | see B1 |
| Why line, loop | PASS | "EACH PILLOW SOAKS UP ONLY ABOUT 180 J" from about 23.2 to 23.6 s and beyond, "1 PILLOW" back at 24.0 s |

**B1 (Major): the answer is on screen from about 20.6 s.**
- count() freezes at T_DROP - 0.4 = 20.58 s, and json last_count_before_reveal = 192 = answer.
- The contact sheet shows "192 PILLOWS" at 20.0 s (about 190), 21.5 s and 22.5 s. Then the hook opens at 20.98 s and the bell lands about 21.3 s.
- So the real reveal is at about 20.6-21.3 s, not 23.0 s. The tail is about 3 s, against the weekly rule "answer at 22-23 s, then 1 s or less to the loop".
- **Fix:** keep the count rising into the drop, and make the stack's final layers the last ones added just before the hook opens at about 22.0 s. Or move T_REVEAL so the landing and stop happen at 22.5-23.0 s. Either way, the last count shown before 22.5 s must be below 192 (Hair Hang showed 3,703 of 4,083).

Minor: the bell is about 15% of frame height from 8 s on. Optional: pull back less (aim for 20% or more).

## 2. KAYAK SHIP
| Check | Grade | Evidence |
|---|---|---|
| Answer | PASS | 0.5 x 1.225 x 0.9 x 11,250 x 36 = 223,256 N, / 80 N = 2,790.7, rounded up to 2,791. 223 kN = 50,190 lbf, 6 m/s = 13.4 mph, 80 N = 18 lbf. Cd 0.9 and 80 N steady towline pull are reasonable |
| Frame 0 | PASS | rocking, zoom, QA motion 4.32 |
| 3 reactions between 5 and 15 s | **FAIL** | see K1 |
| One question line + one counter | PASS | "HOW MANY KAYAKS TO PULL THIS SHIP?" (7 words). The counter says KAYAKERS, which is fine |
| No spoiler | PASS | 2,515 at 22.8 s (96.2% of the pull), 2,791 from 23.0 s |
| Why line, loop | PASS | "THE WIND PINS ITS HUGE SIDE TO THE DOCK" from 23.2 s, "1 KAYAKER" at 24.0 s |
| Template vs Jet Pull | **FAIL** | see K2 |
| Safe zones | Minor | the kayak crowd fills the right 12% and the bottom 20% from about 18 s (frames 18-22.8 s). It is not text, so acceptable |

**K1 (Major): the ship's reactions are not visible on a phone.**
- roll = 2.2° x lurch x (0.6 + 0.6k). At 7.5 s that is about 0.9°, about 10 px at the top of a 650 px ship. Shake is about 2 px.
- QA motion in the first third is 1.83 (typical 4.06). The contact sheet frames at 5.5-14.5 s show the ship in the same pose.
- Same as the Hamster Beam round-2 rejection.
- **Fix:** lean of 4-6° by 5 s (and growing), a visible fender squash, a splash at the waterline, and a clear shove back on each gust. Then re-check that it reacts 3 or more times between 5 and 15 s.

**K2 (Major): it reads as a copy of Jet Pull (AHOBAmJzH2I).**
- Title "They Keep Paddling… When Will the Cruise Ship Move?" vs "They Keep Grabbing the Rope… When Will the Jumbo Jet Roll?". Same words "They Keep … When Will the [giant] [verb]?".
- Same premise: a growing crowd on ropes until the giant moves, with N = resistance / pull per person. The scene docstring says "Jumbo Jet struggle pattern".
- The physics differs (wind vs rolling resistance), but on screen the wind is only drifting clouds and ripples.
- **Fix:**
  - Use a new title shape that leads with the wind, for example "The Wind Pins a Cruise Ship to the Dock… Can Kayakers Win?". Not "They Keep…", and not "How Many…" right after Bell Pillow.
  - Make the wind the visible opponent: gust lines or spray hitting the side, a wind gauge or flag on the ship, and the ship shoved back onto the fenders on each gust.

## Re-inspection (round 2)
Only the changes: Bell Pillow count/drop timing, Kayak Ship lean, wind visuals and title, all prompts, pins, code sentences and Tomorrow lines, the Melt Through Tomorrow line. Plus qa.py on all four files and upload sizes.

---

# Round 2 (final), 17 Dec 2026 about 07:50 IST: only the changes plus file-level checks

Builds: bellpillow mp4/json 07:39, upload 07:40. kayakship mp4/json 07:34, upload 07:36.

**KAYAK SHIP: APPROVED. BELL PILLOW: REJECTED (2 Major).**

X1 is withdrawn. out/meltthrough_seed1.json (07:00) ends with "New physics question every day." and has no Tomorrow line.

## File-level checks
- qa.py: all 4 files ok:true with no FAIL. Loudness -14.1 / -14.0 LUFS. True peak -6.7 / -4.6 dBTP. Loop change 0.23 / 0.28 (bell) and 0.27 / 0.46 (kayak).
- Upload sizes: bellpillow 9,509,919 bytes, kayakship 9,550,517 bytes. Both under 10 MB: PASS.
- No semicolons.
- S1 fixed: each Short now has its own line 1, pin and code sentence.

## Kayak Ship
- **K1 fixed: PASS.**
  - The lean is plain to see in the frames at 5.0, 5.9, 8.8, 12.4 and 13.4 s.
  - The fenders squash, splash rings form at the hull, and the red flag stands out.
  - Gust streaks show at 22.6 s. QA motion in the first third went from 1.83 to 2.41.
- **K2 fixed: PASS.**
  - The new title "The Wind Pins a Cruise Ship to the Dock… Can Kayakers Win?" no longer shares Jet Pull's "They Keep … When Will" shape.
  - The wind is now a visible opponent: flag, streaks and shove-backs. It still uses a crowd on lines, but now it is crowd against wind, which is a different idea from rolling a heavy jet.
- **Answer:** 2,791 is unchanged and correct. There is no spoiler, since the count reads 2,343 at 22.6 s.
- **Minors:**
  - Line 1 ("how big does the kayak crowd get…") is an open question, not one tap. The pin "Team 1,000 or team 10,000?" is one tap, so it is fine.
  - There is no Tomorrow line. Name the next Short if one is scheduled.

## Bell Pillow
- **6 kPa: acceptable, with a note.**
  - Recomputed: F = 6,000 x 0.375 x 8 = 18,000 N. With 17 layers the bell falls 1.45 m and needs a stroke of 10,300 x 1.45 / 7,700 = 1.94 m. The stack has 2.04 m. With 16 layers it needs 2.14 m but has only 1.92 m. 17 x 8 = 136, impact 5.33 m/s, 270 J per pillow. All correct.
  - Is 6 kPa defensible? Pressing a fiber pillow nearly flat takes about seated-body pressure (5-8 kPa) or more, and it stiffens sharply near the bottom. An average of 4-6 kPa over the full stroke is in range, and the description labels it ("in this model … on average, soft at first, stiff at the end").
  - It does look like tuning. The value changed in the middle of QC with no new source, and the answer moved from 192 to 136 (-29%). It is not a defect, because both values are stated model choices, but record the reason in PROGRESS.md and do not change it again.
- **B1 is replaced by a new Major. BP2 (Major): the counter does not match the picture.**
  - The last layer of the stack is in place by about 21.3 s, and the hook opens at 21.73 s.
  - The counter reads 101 at 21.3 s and 111 at 21.8 s, as the hook opens over a full stack of 17 layers. It reads 121-127 at 22.1-22.5 s, while the bell is already crushing the stack. It reaches 136 at 22.6 s, with no pillows being added.
  - A viewer who trusts the counter sees the bell caught on about 127 pillows. The count then keeps rising while nothing is added. That breaks rule 9 and rule 10 (the counter must show what is on screen, and the JSON note says the "pillows on screen are exact").
  - **Fix:** keep the counter in step with the stack, so it reaches 136 when the last layer lands. This gives nothing away. The question is answered only when the bell stops at 23.0 s, and until then the viewer cannot tell whether 136 is enough (the gold color and the why line come at 23.0 s). If you want the full number to appear later, add the last layer later and move the reveal to about 23.3 s.
- **BP3 (Major): the Tomorrow line is false for the schedule.**
  - It reads "Tomorrow: Can kayakers beat the wind…", but Kayak Ship goes out the same day (18 Dec 12:00 and 19:00 ET).
  - **Fix:** "Tonight: Can kayakers beat the wind and pull a cruise ship off its dock?" or "Next: …".
- **Passes:** the why line "EACH PILLOW SOAKS UP ONLY ABOUT 270 J" shows from 23.0 s, and "1 PILLOW" is back at 24.0 s.
- **Minor:** line 1 ends "Guess the count", which is open text. That wording came from my round-1 example. The pin "Under 100 pillows or over?" is one tap, so I did not count it.

## Verdict
This was round 2 of 2, so there is no further QC round.
- Kayak Ship can go out at 18 Dec 19:00 ET.
- Bell Pillow should not be published at 12:00 ET as it is. BP2 needs a re-render with the counter in step. BP3 is a text change. The owner decides whether to publish after those fixes, or to swap in another approved Short for that slot.
