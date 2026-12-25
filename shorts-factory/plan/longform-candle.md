# Long video 1: "The Candle Is Fire. The Sun Isn't." (owner script, 30 Nov 2026)

The owner wrote this script for Predixel. It is the channel's first long video (Videos tab), narrated in the owner's own voice. A real human voice is the "visible human input" that monetization-safety rule 8 asks long videos to have. Length is about 2.5 min (~370 words). Long videos also count toward the 4,000 watch-hour route.

## Status
- [x] Script fact-checked; line 9 corrected (17% -> under 1% visible light).
- [ ] Owner records the script: `H:\My Drive\Voice inbox\SCRIPT - Predixel - candle long video.md`, file name `P1.*`.
- [ ] Night-3D runs build the scenes below once the recording is in (one or two scenes a night, no Short skipped).
- [ ] Assemble, QA, upload as a long video (16:9 1920x1080), thumbnail from ChatGPT (fresh chat), playlist "Fire vs the Sun".
- [ ] Cut 2 prediction Shorts from the same Blender scenes (below). Each links to the long video as its Related video.

## Script (as recorded; numbers = scene)
1. The sun is not fire. But your candle at home is real fire. That small flame releases about 77 joules of heat every second. So what is actually burning inside it?
2. Imagine you have lit a candle on a table during a power cut at night. It's not the wax block that is burning. It is not the wick either.
3. Wax melts between 48 and 68 degrees. The melted wax travels up the center of the wick thread on its own. This is called capillary action. At the top, it turns into vapor. It is that vapor which is burning.
4. Don't believe it? Blow out the candle. Hold a match to the white smoke rising up. The fire will travel down through the smoke and relight the wick.
5. There is no fire inside that flame. It is only burning at the outer edge.
6. It's not gas that gives the yellow light. It is carbon particles glowing from the heat. Each particle is only 20 to 50 nanometers in size.
7. Even though it looks so bright, less than 1% of its energy becomes the light you see. It burns only about 6 grams of wax per hour.
8. If you take this candle to space, the flame won't stretch upwards. It turns into a dim blue sphere about 1.5 centimeters wide, because hot air does not rise there.
9. Saturn's moon Titan is covered in fuel. But nothing burns there, because there is no free oxygen.
10. If the sun were made of coal and burning, it would have burned out in about 4,000 years. But it is about 4.5 billion years old. What happens there is not burning. Atomic nuclei are fusing together. Every second, 4 million tons of matter turns into light.
11. Another surprise: kilogram for kilogram, your body makes more heat than the sun.
12. As far as we know, this is the only world where fuel and free oxygen meet in one place. That is why the sun was never fire. The candle on your table is fire.

Fact notes: 77 W and 6 g/h agree (paraffin ~42 kJ/g); paraffin melts ~46-68 C; soot primary particles 20-50 nm; candle luminous efficiency ~0.04%; microgravity candle flames are small blue spheres (NASA); Titan has methane/ethane lakes, no free O2; sun ~3.8e26 W = ~4.3 Mt/s; sun ~0.0002 W/kg vs body ~1.2 W/kg. Small wording fixes only (scene 4, 7, 9, 10) so it reads aloud cleanly; meaning unchanged.

## Scenes (Blender 4.5, EEVEE, 16:9; one look: dark room, warm candle, minimal labels)
1. Candle on a table in the dark, flame flicker; "77 W" label. Cut to a distant sun for the contrast line.
2. Power-cut room, slow push-in to the flame.
3. Cutaway candle: melt pool, liquid wicking up the wick (animated particles), vapor at the tip igniting.
4. Flame snuffed, smoke column, match: fire runs down the smoke to the wick (the money shot; also Short A).
5. Cross-section of the flame: dark inner cone (unburnt vapor), thin burning outer edge.
6. Zoom into the yellow zone: glowing soot spheres with a 20-50 nm scale bar.
7. Energy split bar (heat/infrared vs <1% visible light); wax block shrinking 6 g in an hour (time-lapse).
8. Same candle in orbit: flame collapses to a dim blue ball (also Short B).
9. Titan: orange haze, methane lake, a match that won't strike.
10. Sun as a coal ball burning out on a 4,000-year clock vs a 4.5-billion-year clock; fusion glow.
11. Scale: person vs sun, W/kg bars.
12. Back to the table candle; slow pull-out; end.

Captions: the script words (owner voice timed by faster-whisper, same tool approach as Science in 10s). Sound: our own synthesized bed under the voice, voice on top at -16 LUFS integrated. No stock media.

## Prediction Shorts from the same scenes (Predixel question format, rule 9)
- A "Light the smoke. Will the candle relight?" (scene 4, answer shown at the end, then "the vapor in the smoke is the fuel").
- B "Light a candle in space. What shape is the flame?" (scene 8; answer: a dim blue ball).
These are new mechanics, not parameter swaps, and each needs its own look per rules 8 and 11.
