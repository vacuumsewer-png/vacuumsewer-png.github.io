## Night-3D build on owner request (17 Dec 06:20 IST, owner: "do next video in 3D", overrides the 3D pause)
Task: build and render one 3D Short now (SCALE, new mechanic: stream of baseballs from a hopper chute tips a 70 kg fridge, torque vs tipping edge).
Done:
- [x] Blender was missing from D:\tools (folder empty): reinstalled official 4.5.18 LTS portable to D:\tools\blender-4.5 (SHA256 checked).
- [x] blender/fridge3d.py + blender/post_fridge.py written. Switched baseballs to basketballs (2,600 bodies ran 6 s/frame). Tuned: 600 basketballs, 60 kg fridge, gate 0.30 to 0.62 m over 24 s. Tuning run: tip 25.37 s, answer 221.
- [ ] full render to out/3d_fridge/ (frames 80+, FR_RFROM=80)
Next: when the render finishes, py blender/post_fridge.py out/3d_fridge, qa, mkupload, contact sheet, QC. Must stop by 09:15 IST (office hours) and checkpoint here if unfinished.
Status: IN PROGRESS
## Night-3D run (scheduled 16 Dec 22:30, fired 17 Dec 06:12 IST, late)
Task: build and render one 3D Short.
Done:
- [x] git pull, read monetization, strategy, PLAYBOOK. Free RAM 2.9 GB.
- [x] 3D pause check (13 Dec scan: 3D resumes only when one passes 5K): Plank Snap 3D 1,418 views, Safe Drag 3D 1,314. Pause holds, no render. Bowling 3D stays held (CRUSH paused until 27 Dec).
Next: next night-3D run re-checks Plank Snap and Safe Drag (or any newer 3D) for 5K. Daily run carries on with 2D builds (MELT THROUGH next, TRIES at most 1 in 3).
Status: DONE
## predixel-daily run (scheduled 16 Dec 05:00, fired 16 Dec 09:47 IST, late)
Task: predixel-daily 16 Dec 2026: tracker, journal, package and schedule bowling_3d, build MAZE FLOOD and TIPPING POINT, refill buffer, playbook, commit.
Done: nothing started (no git pull, no Studio work).
Next: run the full daily routine from step 0 after 19:15 IST today. Buffer is empty from 16 Dec (last scheduled slot 15 Dec 19:00 ET), so schedule bowling_3d and new builds first.
Status: WAITING, resume after Quavac office hours (fired Wed 09:47, inside Mon-Fri 9:15-19:15).

Task: predixel-daily 13 Dec 2026: tracker, journal, upload and schedule the ready Shorts, builds, playbook, commit.
Done:
- [x] tracker + journal
- [x] 6 Shorts scheduled: Umbrella Bus pVcOKywkCKo (13 Dec 12:00 ET), Safe Drag 3D XyY8GjzWGRs (13 Dec 19:00), Ice Anvil JEiEkr17gDk (14 Dec 12:00), Plank Snap 3D 9YED6WuZkG4 (14 Dec 19:00), Ant Picnic HNFOWBhUbeU (15 Dec 12:00), AA Car a_yy8xr-i9M (15 Dec 19:00). Related videos and languages set. Files on H:.
- [x] Rowboat 3D QC REJECTED, not uploaded (PLAYBOOK inventory 38)
- [x] PLAYBOOK inventory and log, commit, push
Next: next daily run builds 2 more tiny-vs-giant Shorts (buffer is 6 of 14 slots, next free slot 16 Dec 12:00 ET). Still open: ChatGPT titles and thumbnails for all Shorts since 4 Dec, playlist "How Many Does It Take?", Community poll, rowboat fix (night-3D run).
Status: DONE

## Night-3D run (scheduled 15 Dec 22:30, fired 16 Dec 09:46 IST, late)
Task: build and render one 3D Short (weekday, so a Short, TRIES family first).
Done: nothing started.
Next: run the night-3D job from step 1 (git pull) after 19:15 IST today.
Status: WAITING, resume after Quavac office hours (fired Wed 09:46, inside Mon-Fri 9:15-19:15).

## Night-3D run (fired 13 Dec 10:57 IST, late)
Task: build and render one 3D Short.
Done:
- [x] BOWLING BALL vs TENNIS BALLS: out/bowling_3d.mp4 + out/bowling_3d.json, upload copy out/upload/bowling_3d.mp4 (9.37 MB), qa PASS, contact sheet checked, frames deleted. Answer 986.
Next: daily run packages (ChatGPT title + thumbnail) and schedules it.
Status: DONE

## Night-3D run (fired 14 Dec 09:15 IST, scheduled 13 Dec 22:30)
Task: build and render one 3D Short.
Done:
- [x] Read monetization, strategy, PLAYBOOK. 13 Dec scan paused 3D (unless one passes 5K) and CRUSH (until 27 Dec), so no render tonight.
- [x] Rowboat 3D dropped (PLAYBOOK inventory 38). No P1 recording for the candle video.
Next: daily run holds Bowling 3D (CRUSH) until 27 Dec. Night-3D resumes when Safe Drag or Plank Snap passes 5K (48 h kill check 15-16 Dec).
Status: DONE

## Daily run 14 Dec (fired 09:15 IST)
Task: predixel-daily 14 Dec: tracker, journal, publish, build 2, playbook, commit.
Done:
- [x] tracker + journal
- [x] Studio check: BLOCKED, Browser pane redirects to accounts.google.com sign-in. No upload/schedule/pin.
Next: build 2 tiny-vs-giant Shorts (builder agent), QA, QC, then commit.
Status: IN PROGRESS

## Builder agent 14 Dec (2 tiny-vs-giant Shorts)
Task: build HAIR HANG and PIGEON TIP Shorts (SCALE), render, upload copies, qa.
Done:
- [x] HAIR HANG: scenes/hairhang.py, out/hairhang_seed1.mp4 + .json, out/upload/hairhang_seed1.mp4 (9.18 MB), qa PASS both, answer 4,083
- [x] PIGEON TIP: scenes/pigeontip.py, out/pigeontip_seed1.mp4 + .json, out/upload/pigeontip_seed1.mp4 (9.04 MB), qa PASS both, answer 273
Next: daily run: QC (iq-qc-inspector), package and schedule both.
Status: DONE (builder part)

## Daily run 14 Dec, paused ~10:10 IST
- [x] tracker + journal. Studio BLOCKED: Browser pane signed out (accounts.google.com), nothing scheduled. Buffer ends 15 Dec 19:00 ET.
- [x] Hair Hang (answer 4,083) and Pigeon Tip (answer 273) built, qa PASS, QC round 1 REJECTED (H1 slack chain shows few hairs holding 900 lb, P1 base tips visibly before the answer, S2 same skeleton, S3 templated prompts/pins, no 'Made by Predixel' line, Tomorrow lines point at each other). Fix round was started and stopped midway: scenes/hairhang.py and scenes/pigeontip.py may be partly edited, re-render needed.
- Bowling 3D held (CRUSH paused until 27 Dec).
Next: apply the QC round-1 fix list (H1, H-m1..m3, P1, P-m1, P-m3, S1-S3, human-input lines), re-render both, remake upload copies, qa, QC round 2, then once YouTube is signed in schedule Hair Hang 16 Dec 12:00 ET and Pigeon Tip 16 Dec 19:00 ET.
Status: WAITING, resume after Quavac office hours (new owner rule 14 Dec: no non-Quavac work Mon-Fri 9:15-19:15 IST). Also needs owner sign-in to the Predixel Google account in the Browser pane.


## Night-3D run (fired 14 Dec 22:39 IST)
Task: build and render one 3D Short.
Done:
- [x] Checked pause rule: Safe Drag 3D 1.1K views after ~40 h, no 3D over 5K, so no render (PLAYBOOK log). Umbrella Bus 53K.
Next: daily run resumes the Hair Hang / Pigeon Tip QC fixes (buffer ends 15 Dec 19:00 ET). Night-3D resumes only if Plank Snap or Safe Drag passes 5K.
Status: DONE

## Daily run 15 Dec (fired 05:12 IST)
Task: predixel-daily 15 Dec: tracker, journal, fix Hair Hang / Pigeon Tip per QC round 1, QC round 2, schedule, playbook, commit. Must stop by 09:15 IST (office hours).
Done:
- [x] tracker + journal. Browser pane signed out again (accounts.google.com).
- [x] QC round-1 report saved to plan/qc_2026-12-14_hairhang_pigeontip.md
- [x] Hair Hang fixes were already in code and rendered 14 Dec 09:54. Its upload copy was truncated, remade (9.15 MB), qa PASS.
- [x] Pigeon Tip fixed (flat base until reveal, new rhythm, two-line question, counter left, two-line why, new prompt/pin/human line/Tomorrow line), rendered, upload copy 9.10 MB, qa PASS.
Next: QC round 2 (iq-qc-inspector), then schedule when YouTube is signed in.
Status: IN PROGRESS


- [x] QC round 2: Hair Hang APPROVED, Pigeon Tip REJECTED (2 Majors). Both Majors and the minors fixed, re-rendered, qa PASS. Pigeon Tip waits for the owner's OK for QC round 3.
- [x] Hair Hang scheduled AaUvtIM8Kow 16 Dec 12:00 ET through Chrome, Related -> Egg Car, files on H:.
- [x] PLAYBOOK + commit 1f6b541 pushed.
Next (15 Dec run): builder agent makes 2 new Shorts, then QC, then schedule 16 Dec 19:00 ET and 17 Dec 12:00 ET. Stop by 09:15 IST.
Status (15 Dec run): IN PROGRESS

## Builder agent 15 Dec (2 tiny-vs-giant Shorts)
Task: build two new SCALE tiny-vs-giant Shorts with new objects, goals and physics, and separate skeletons.
Done:
- [x] HAMSTER BEAM: scenes/hamsterbeam.py, out/hamsterbeam_seed1.mp4, upload copy out/upload/hamsterbeam_seed1.mp4 (9.56 MB). Answer 3,334 = ceil(1000 W / (0.5 W x 0.6)). qa 0 failed, both builds INFO.
- [x] FAN MILL: scenes/fanmill.py, out/fanmill_seed1.mp4, upload copy out/upload/fanmill_seed1.mp4 (9.69 MB). Answer 878 = ceil((4/5)^2 x 96 m2 / 0.07 m2). qa 0 failed, both builds INFO.
- Scratch frames deleted.
- [x] QC round 1 fixes (15 Dec, about 05:57 IST): HB1 to HB4 and HB-m1 to m3, FM1 to FM5 and FM-m1 to m4, bed ducked before late reactions in both. Re-rendered both, new upload copies (hamsterbeam 9.54 MB, fanmill 9.71 MB). qa on all 4 files: 0 failed, every mix note INFO (onset gap fixed).
- [x] QC round 2: Fan Mill APPROVED (untouched since). Hamster Beam R2-HB1 fixed (06:0x IST): filament flickers dull red-orange on every surge from the first hamster (no beam, no halo), lantern rattle about 4.5 px plus tower shudder, lens creak 7 degrees unlit. Title kept as set by the coordinator. Re-rendered, new upload copy, qa 0 failed with all notes INFO on both Hamster Beam files.
Next: Hamster Beam needs the owner's OK for a third QC round before it can be published. Fan Mill is ready.
Status: WAITING ON USER (owner OK for Hamster Beam QC round 3)
- [x] Fan Mill QC APPROVED (round 2), scheduled 0a3ov1wk9jw 17 Dec 12:00 ET, Related -> Jet Pull, files on H:. Commit 07117a1 pushed.
- [x] Hamster Beam and Pigeon Tip both rejected on QC round 2, fixed and re-rendered, qa PASS. Each waits for the owner's OK for a third QC round.
Next (15 Dec run): owner decides on QC round 3 for Hamster Beam (slot 16 Dec 19:00 ET, before 17 Dec 05:30 IST) and Pigeon Tip. Next daily run builds 2 more (buffer 4 of 14).
Status (15 Dec run): WAITING ON USER (OK for QC round 3 on Hamster Beam and Pigeon Tip)

## predixel-pin-comments (scheduled 16 Dec 05:40, fired 16 Dec 09:47 IST, late)
Task: pin a prediction comment on every public Predixel Short, reply to viewer comments.
Done: nothing started (no browser, no comments, no commit).
Next: run the pin task from step 1 after 19:15 IST today.
Status: WAITING, resume after Quavac office hours

## Daily run 17 Dec (fired 06:14 IST)
Task: predixel-daily 17 Dec: tracker, journal, build 2, QC, schedule, playbook, commit.
Done:
- [x] git pull (up to date). Remote Control refused (needs approval).
- [x] Built-in browser: YouTube signed out (accounts.google.com). Tab closed.
- [ ] tracker running, builder agent making MELT THROUGH + one SCALE Short (deadline 08:45 IST)
Next: journal, then QC both builds, upload via Chrome (uploads only) and schedule from 17 Dec 19:00 ET. Stop at 09:15 IST (office hours).
Status: IN PROGRESS

## Builder agent 17 Dec
Task: build MELT THROUGH (TRIES family) and one new SCALE tiny-vs-giant Short, render, upload copies, qa.
Done:
- [x] MELT THROUGH: scenes/meltthrough.py, out/meltthrough_seed1.mp4 (24.1 s, fits at 23.0 s), upload copy out/upload/meltthrough_seed1.mp4 (9.08 MB). Answer TRY 5 (half-diagonal 24.75 cm vs 25 cm hole, try 4 misses by 2.3 cm, 114.6 kg -> 73.9 kg). qa 0 failed on both files, sound builds and picture builds INFO.
- [x] BOULDER STOP (SCALE, new physics: impulse + angular momentum of a rolling sphere): scenes/boulderstop.py, out/boulderstop_seed1.mp4 (24.07 s, reveal 23.0 s), upload copy out/upload/boulderstop_seed1.mp4 (8.96 MB). Answer 26,763 tennis balls = ceil(1.4 x 11,310 kg / (0.057 kg x 1.6) x ln(35/30)). qa 0 failed on both files, all mix notes INFO. Kittens/monster truck skipped: rolling resistance + crowd moving a vehicle overlaps Jet Pull.
- Scratch frames deleted. Renders use --workers 3 (8 workers ran the PC out of memory once).
Next: QC (iq-qc-inspector) on both, then schedule. Not next to each other's skeleton peers: Melt Through is TRIES (counter low, one-line question), Boulder Stop has the counter under the question.
Status: DONE (builds), waiting for QC
- [x] QC round 1 fixes (17 Dec, about 06:55 IST), see plan/qc_2026-12-17_meltthrough_boulderstop.md:
  - Melt Through M1: new model. Faces melt 1.3 cm per hour-long wait (about 1.1 kW/m2), edges melt 2x faces as a stated simplification (corner radius +1.84 cm per wait), hits only chip about 0.15 kg off the front corners (energy limited, no effect on fit). Answer still TRY 5 (half-diagonals 34.94, 32.34, 29.74, 27.14, 24.54 cm), kg now 114.6 -> 54.3. New prompt "Pick 2, 3, 4, 5 or 6", why "EDGES MELT TWICE AS FAST", why fades in at 23.0 s, question fit 820 px, Tomorrow line names Boulder Stop, fewer and smaller chips.
  - Boulder Stop B1: line 1 "How many tennis balls stop a rolling 12-ton boulder? Pick 3,000, 30,000 or 300,000 👇" (11,310 kg = 12.5 US tons). Chips replaced by dust puffs, cracks static, why at 23.0 s, question fit 820 px, Tomorrow line names Melt Through, "ball machines" removed from the description.
  - Re-rendered both (--workers 3), new upload copies, qa on all 4 files.
Next: QC round 2 (changes only).
