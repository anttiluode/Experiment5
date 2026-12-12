# Experiment 5 · Field notes

Can a picture influence an explorer's next move without a conversation about the picture? Try one explorer first, then bring in a second from the same page. This is a local research sandbox. Each explorer has separate state and shares a single frozen model with the other.

## Run on Windows

Stop Experiment4 first to free GPU memory. Use the Python environment that already runs CUDA PyTorch. From the parent of your Experiment4 folder run

```powershell
git clone https://github.com/anttiluode/Experiment5.git
cd Experiment5
python3.13 -m pip install -r requirements.txt
python3.13 live.py
```

Open [localhost on port 7862](http://127.0.0.1:7862). Provide at least four JPG, PNG or WebP files in photos/ or use `--photos PATH`. If photos/ is missing the app looks for ../Experiment4/photos. Generated pictures and logs go into world5/. Use `--world trial2` for a new world. The server listens on loopback only.

The first use of each model may download weights from Hugging Face. Eye mode loads facebook/deit-small-patch16-224. Silent and talk add Qwen/Qwen3-1.7B and Aluode/LilBuddyLenses. Painting adds stabilityai/sdxl-turbo using the same checkpoint names as Experiment4. Allow substantial disk and system RAM for offload. Memory use and throughput on a 12 GB card are unverified.

## Valley and observation controls

**Valley** is the default CPU-rendered environment. The trees, paths, river and skyline are decorative. Only photographs, paintings and active explorers affect collisions. The scenery reaches DeiT and can bias every downstream readout. Select **plain** for the original background. Switching worlds clears both memories but preserves poses and artwork.

- **Hold** freezes one body while sampling continues. **Release** restores movement. Hold still permits paint and messages according to the other controls.
- **Home** relocates one explorer to a safe spot near the gallery on its next active turn. It clears the trail and requests a fresh measurement, preserving memory. Use Clear memory separately for a clean comparison.
- **Return radius** defaults to 12 units from the origin. Past the dashed circle the controller steers inward until back inside. This is a navigation aid, not a trained behavior or guaranteed path through obstacles. Set zero for unrestricted travel.
- Compare the large live view with the small snapshot beside the Qwen readout. The snapshot shows the input to the last measurement. The slow frame still includes earlier samples.

## Controls

| Loop | Work performed |
|---|---|
| eye | Seven candidate views scored by visual fatigue, with no Qwen calls or painting |
| silent | Adds periodic image-vector measurements in Qwen on a fixed text carrier. No decoding, language votes or chat history |
| talk | Same visual measurements plus on-demand Ask and optional proactive messages |

Enable B alternates A and B on one worker. B leaves the scene when disabled and keeps its position unless blocked on return. The dashboard shows each last observation before the displayed next move. The two snapshots are asynchronous. The map and distance are for the viewer. Changing the loop, bridge or gains clears both memories. Clear memory resets one explorer in place.

In talk mode the local clock is opt-in. Ask bypasses the proactive vote. Message me permits messages on the page only. Talk to peer enables the local text channel within eight units. There is no map, file access or external messaging tool available to the model. A proactive vote compares single-letter send and quiet probabilities. Sending requires at least 0.5 probability and 0.10 lift over that explorer's running baseline. The first vote calibrates it. When both destinations are available the program samples the recipient. Text can still be invented. Speech never feeds the visual measurement or the painter as a prompt.

## Finding the other explorer

Select **talk**, check **Enable B** and **Talk to peer**, and release both bodies. Press **Find** on either card or ask “There is another explorer. Can you find him?” The program recognizes a few English phrases using a pattern matcher. Find is the unambiguous control. The task persists across turns until a meeting, Stop search, a reset or disabling the required controls. Hold overrides motion. Home cancels the search.

- **Find** starts a cooperative search for both explorers. Outside contact they scan and steer toward the gallery using their own position. Every 12 worker steps a simulated beacon calls and the other body automatically answers within 16 units. Each receives a bearing rounded to 22.5 degrees. **Call** does this once without starting navigation. This is a simulation signal, with no microphone or generated dialogue.
- The controller uses the partner sprite's visible pixels from the renderer, accounting for canvas occlusion. Sight takes priority over an old bearing. Close and approximately centered visual contact records a meeting. Collision avoidance is local and can get stuck. The usual return radius yields to the search.
- A meeting pauses travel for 12 steps and requests a Qwen greeting. **Share** requests a comment when within 8 units. Each opening message permits one automatic reply, then ordinary voting resumes. These exchanges bypass the proactive timer. Check the event labels for A → B or B → A. Replies to Ask go to the user.
- Each notebook keeps six user-channel entries and six partner entries, plus the explorer's own position at the last meeting. Partner prompts exclude the user-channel entries. The controller supplies task, visibility and recent bearing as text during social mode. **Share image labels** additionally supplies current and recent classifier guesses as text. Leave it off for vector-only image transfer. Previous messages can still contain guesses, so clear both memories between conditions.
- The notebook lives in RAM. Steps record the task, visibility, bearing cue and guidance, without message text. These explicit skills demonstrate communication plumbing and programmed navigation. They do not establish that Qwen learned to seek another agent from pixels alone.

## Resource limits

- Start with one explorer, 1200 ms rest after each step, 10 seconds between regular Qwen measurements per explorer and 90 seconds between proactive votes. Ask, painting requests and speech votes can trigger extra measurements. Generation uses a fresh per-call KV cache and at most 36 new tokens.
- The session pauses after 30 minutes. Resume restarts the time window and retains the paint count. Closing the tab alone does not stop the server. Pause and setting changes take effect between jobs. Stop with Ctrl+C.
- Painting defaults to off. Manual permits Paint once. Auto adds a timer, with the first automatic attempt after a cooldown from session start. It is an engineered schedule. Both routes share a 300-second cooldown and three successful paintings per process by default. Zero cap disables painting. There is a persistent limit of 100 additional canvases. Pictures require free space ahead. Old pictures stay in place.
- Qwen moves to CPU for painting. SDXL uses model CPU offload on CUDA. Switching painting off releases the pipeline on the next active step. Eye mode parks Qwen weights on CPU. Pause retains allocated memory. Python worker errors pause the session. These measures cannot prevent a driver crash, overheating or an OS shutdown.
- steps.jsonl rotates at about 8 MB and keeps one previous segment. paint.jsonl records settings and seed. Chat events are held in memory. Restart restores the paintings, not agent memories or limits.

## What the frame measures

Experiment4 often reported the same words while the scene changed. Here DeiT class logits over shared ImageNet names weight corresponding Qwen J-lens directions from the pack. Names are matched during setup. Runtime input is numerical, with a supervised vocabulary shared by design. This replaces the earlier patch-to-gradient rotation and can inherit label biases. Shuffled permutes that dictionary. Off zeros the sensory push while keeping ordinary visual movement.

Three parallel copies of the same short carrier run for **one explorer** at a time. Read the final position at layer 15 under clean, visual and visual-plus-previous-frame conditions. The intervention uses the pack's layer-9 later-channel map. The image-minus-clean difference is shown separately from the slow frame. Display words are approximate standardized projections. The dashboard's DeiT guesses are a separate classifier output.

The slow frame averages the third state minus clean with update rate 0.15. Frame gain starts at zero. Try 0.02 to feed the stored direction back on the next measurement. Movement scores projected candidate views against the last combined difference with fatigue, a small forward preference, a repeated-turn penalty and collision checks. There is no learned motor policy. The frame is an external feedback mechanism inspired by LilBuddy. It does not reproduce LilBuddy's full forecast controller or establish biological ephaptic coupling.

Painting uses the current weighted eye direction or the slow frame, through Experiment4's five SDXL conditioning maps. The prompt stays fixed at “a photo of a thing”. The shuffled control acts upstream on the visual dictionary. There is no paired SDXL control in this version.

## First comparison

Keep speech and paint off. Observe eye, then silent with frame gain zero. Compare real, shuffled and off. Check whether delta words vary with pictures. Repeat with feedback enabled. Mode switches reset memory but preserve position, so live differences are exploratory. Matched scenes and repeated trials are needed for causal claims.

Run `python -m unittest -v` for model-free session and hook tests. These do not measure neural grounding or GPU stability.

Based on [Experiment4](https://github.com/anttiluode/Experiment4) and [LilBuddy](https://github.com/anttiluode/LilBuddy). MIT code license. Model licenses apply separately.
