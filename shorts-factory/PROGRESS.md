Task: predixel-daily run 6 Dec 2026.
Done: [x] pull, tracker, journal; [x] built-in browser checked: not signed in to YouTube (Google sign-in page), so no Studio work; builder agent started for coconutanvil + jetpull
Next: when the builder finishes: check reports, PLAYBOOK inventory + decision log, commit, push. Studio work (schedule marblepool, capstan/pumpkin/piano thumbnails, pins) waits on the owner signing in to YouTube in the Claude Browser pane.
Status: DONE (QC APPROVED, committed and pushed)

Task: predixel-daily run 4 Dec 2026.
Done: [x] pull, tracker, journal; built capstan + suctionpiano (QA pass); playbook, commit, push
Next: when Chrome connects: package + schedule capstan, pumpkinvise_3d, suctionpiano; Related videos; move to H:; pins
Status: IN PROGRESS (uploads done in chat session 4 Dec; thumbnails + pins left for the next daily run)


Task (night-3d, 4 Dec): build+render ONE new 3D SCALE Short (apples vs a bowling ball on a balance), do not upload.
Done: [x] pull, strategy read; [x] blender/applescale3d.py written (never run in Blender); [x] 4 Dec: no P1.* in Voice inbox, no Blender copy found on the laptop, free RAM 0.3 GB
Next: restore Blender 4.5 LTS to D:\tools\blender-4.5\blender.exe, sim-only test (blender -b -P blender\applescale3d.py -- out\3d_applescale 780 16 0), tune, stills, full render, post_applescale.py, QA, mkupload, contact sheet, playbook line.
Status: WAITING ON USER (D:\tools is empty, third night blocked. Needs a yes to download the ~400 MB Blender 4.5 LTS Windows portable zip from blender.org, or unzip it to D:\tools\blender-4.5)

Builder agent (capstan + suctionpiano):
- [x] A capstan: scenes/capstan.py, out/capstan_seed1.mp4/.json, out/upload/capstan_seed1.mp4, qa PASS. Answer 3.
- [ ] B suctionpiano: next
- [x] B suctionpiano: scenes/suctionpiano.py, out/suctionpiano_seed1.mp4/.json, out/upload/suctionpiano_seed1.mp4, qa PASS. Answer 12. Builder agent finished (no commit).

Owner-approved upload (4 Dec, chat session): [x] Capstan scheduled -FPWnKQJgU4 4 Dec 12:00 ET (22:30 IST). Next: Pumpkin Vise 4 Dec 19:00 ET (5 Dec 05:30 IST), Suction Piano 5 Dec 12:00 ET (22:30 IST), Related videos, move files to H:.
[x] Pumpkin Vise scheduled BJua7DoG2YY 4 Dec 19:00 ET (5 Dec 05:30 IST). Tags did not stick on it (0 chips).
[x] Suction Piano scheduled 98uLByEUNpA 5 Dec 12:00 ET (22:30 IST). Next: Related videos (Capstan->Balloon Lift, Pumpkin->Clay Pot, Piano->Melon Seesaw), Pumpkin tags, playbook, move files to H:.

## Night 3D run, 5 Dec 2026 (predixel-night-3d)
Task: build and render ONE new 3D SCALE Short (apples vs bowling ball on a balance). Do not upload.
Done: [x] pull; [x] RAM 4.6 GB free; [x] no P1.* in Voice inbox; [x] Blender 4.5.17 LTS found at C:\Users\KarthikeyanSelvaraj\tools\blender\blender-4.5.17-windows-x64\blender.exe (D:\tools path still empty, no download needed); [x] sim-only test of blender/applescale3d.py (about 16 s, 780 frames, runs end to end).
Blocker: the beam never tips. Angle stays at -0.130 on every frame, answer null. Blender prints 13 dependency cycles because the passive collision boxes and the pans are parented to the active beam rigid body. Next: remove rigid-body parenting (give each child its own passive body placed by script, or drive pans with a hinge-free kinematic/keyed beam), re-run the sim test, check sim.json shows a tip, then full render, post, QA, mkupload, stills, playbook line.
Status: IN PROGRESS, blocked on sim fix (no render, no upload). Not run in a Short-making chat session.

## Weekly scan, 6 Dec 2026 (predixel-weekly-analytics)
Task: weekly channel scan, report, rules, commit.
Done: [x] pull; [x] public scan of 34 Shorts (Studio not signed in in the built-in browser); [x] research/weekly/2026-12-06.md; [x] predixel-daily + predixel-pin-comments rules; [x] PLAYBOOK decision line
Next: none (next weekly scan ~13 Dec).
Status: DONE (QC APPROVED, committed and pushed)

## Night 3D run, 6 Dec 2026 (predixel-night-3d)
Task: finish the apple-vs-bowling-ball SCALE Short (blender/applescale3d.py). Do not upload.
Done: [x] pull, RAM 4.3 GB free, no P1.* in Voice inbox (remote control refused: unattended run); [x] sim fixed: beam is now one kinematic collision mesh turned by a torque integration from Bullet's apple positions (no hinge/compound, no cycles), apples hold 3 frames at spawn before release (were launched at ~1000 m/s); [x] rescaled (pivot 3.4 m, pans 1.5 m, low front lip, camera 12->10.6 m at 27 deg); answer 46 (by weight 41), cross 21.8 s; [x] blender/post_applescale.py written
[x] first full render + post + QA PASS, but QC inspector REJECTED (falling apple counted, wrong cause in the note, counter passed the answer before the reveal). Fixed: settled-apple rule (below rim, under 0.5 m/s), Q 0.968, 840 frames, counter frozen at the lift frame, tilt note, no answer in description.
Next: re-render out/3d_applescale 840 frames (running), post, qa, mkupload, contact sheet, re-run QC until APPROVED, delete PNGs, playbook, commit, push.
Status: IN PROGRESS

## Builder agent 6 Dec (coconutanvil + jetpull)
- [x] A coconutanvil (CRUSH ep5): scenes/coconutanvil.py, out/coconutanvil_seed146.mp4/.json, out/upload/coconutanvil_seed146.mp4 (9.25 MB), qa PASS on both (all mix notes INFO, both escalation lines INFO). Answer 320 pieces (hidden as ??? until 22.6 s), 24.2 s.
- [x] B jetpull (SCALE ep11): scenes/jetpull.py, out/jetpull_seed1.mp4/.json, out/upload/jetpull_seed1.mp4 (9.15 MB), qa PASS on both (all mix notes INFO, both escalation lines INFO). Answer 59 people (jet rolls at 22.4 s), 24.2 s. Builder agent finished (no commit, no upload).
- [x] QC fixes (6 Dec, same seeds): jetpull: description no longer states the count, physics line "ROLLING RESISTANCE = 1.5% OF 397,000 LB / 5,955 LB / 101 LB PER PERSON", roll payoff stronger (ROLL_A 8, crowd backs toward camera with the jet, 12% push-in, tire dust and streaks). coconutanvil: regular hoists capped below the question (smaller anvil, coconut 50 px lower), last hoist yanked out of frame while the question steps aside, LAST HIT shown only while the anvil is out of frame, physics line "12 FT DROP = 2x THE 6 FT DROP". Both re-rendered, upload copies remade (9.26 MB / 9.13 MB), qa PASS 16/16 on all four files, all notes INFO. Dissolve loop kept.
