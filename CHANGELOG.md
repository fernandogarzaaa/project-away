# Changelog

Release notes for Project Away, newest first. The newest release is summarised at the end of the
[README](README.md). Downloads: https://github.com/fernandogarzaaa/project-away/releases

## What's new in 0.1.38

- **`away doctor` checks the downloads too**: it says when the speech model for voice typing is not downloaded
  yet, and when the drive is too full for the downloads (about 1.6 GB on a typical install) it says how much to
  free up before running setup, instead of setup failing part way.
- **Misspelt settings get a "did you mean"**: a setting Project Away ignores because of a typo now shows the one it
  probably meant, for example `hands.cursr (did you mean hands.cursor?)`, in `away doctor`, `away config show`,
  setup and the warnings.
- **Typing `away` on its own, or a misspelt command, gives a short answer**: `away doctr` says
  "Did you mean: away doctor?", everyday words like `away start` point at `away tray`, and plain `away` shows
  three examples, instead of a long list of command names.
- **The newest version always stays "Latest" on the download page.** An older release that finishes building late
  (one waited hours for a Mac build machine) no longer takes the "Latest" label, so the in-app updater and the
  download link always offer the newest version.

## What's new in 0.1.37

- **The Mac Settings window says when your settings file had a mistake.** It opens on the default settings (as
  0.1.36 does everywhere) and now shows that in an orange line at the top instead of silently looking reset. The
  line goes away once you change a setting, which writes a good file again; your old file stays as
  `config.yaml.broken`.
- **Settings > Live agent lists your last wake attempts**: "Sent to <name>", "Too late for <name>: ...",
  "Not sent to ...", newest first with the time, so "it ignored me" has an answer. The running app keeps the last
  20 in `liveagent/attempts.json` in its data folder (the sentence and the time, nothing else).
- **Gesture Studio's "That was wrong" button reaches the running app**, the same as saying "that was wrong":
  connected agents and the misfire check hear about it, not only Studio's 'no gesture' examples. Settings leaves a
  small note in the data folder that the app picks up within a second (only this one message is accepted, and an
  old note is ignored).
- **"Who can see what" in one command**: `away agent who` lists every permission (see my gestures, see my camera,
  see my screen, change my settings, use my computer, run checks, share my logs) with the connected agents that
  have it, and says "nobody" where none do.

## What's new in 0.1.36

- **A settings file with a typo no longer stops Project Away.** It starts on the default settings, keeps a copy of
  your file as `config.yaml.broken` and tells you so (tray notice, Settings status line, `away doctor`).
- **`away doctor` speaks plain words**: what works, what is missing, and the one command that fixes each piece.
  Scripts and `away doctor --json` still get the full JSON.
- **Agents can set where gestures work**: "ignore my hand in the bottom left of the camera" edits Gesture Studio's
  zone map (`zones` domain: `ignore` / `allow` / `clear`). You approve it first, Undo puts it back, and an agent
  can never leave less than a quarter of the camera picture for your hands.
- **Camera hand-over**: the app now says who borrowed the camera before it lets go, so the tray and Agent Link
  never show the camera as free while Settings or Calibrate is using it (this also fixed a Windows CI failure).
- Older release notes moved to [CHANGELOG.md](CHANGELOG.md); CI and release actions moved to their Node 24
  versions; type-check fixes for mypy 2.5.

## What's new in 0.1.35

The Mac release: Project Away now feels like a Mac app and uses the Mac's own hardware.

- **Dictation on the Apple GPU.** On Apple Silicon, Whisper runs through MLX: about 7x faster than before on an M5
  (an 8 s phrase in 0.25 s instead of 1.9 s). It falls back to the CPU by itself if the GPU path fails.
- **Tracking on the Neural Engine.** Hand-landmark and eye tracking use Core ML where it measures faster (about 6x and
  20x on an M5); the other models stay on the CPU.
- **A native Settings window** (SwiftUI, Liquid Glass on macOS 26+): sidebar, search, a Permissions page, one window
  at a time. Tabs not ported yet open the classic window through "More settings".
- **Permissions that survive updates.** Mac builds are signed with one fixed certificate instead of ad hoc, so macOS
  no longer drops Accessibility and Input Monitoring on every update. Coming from 0.1.34 you allow them once more;
  the app clears the old build's leftover entries itself.
- **A new app icon**, a menu bar icon that follows light and dark mode, and native macOS notifications.
- **Errors are kept.** An app opened from Finder gets /dev/null for its output, so every Mac error was lost; they now
  go to away.log.
- **Mac-native hardware text**: unified memory instead of VRAM, and no NVIDIA GPU pack offer.
- The new icon on Windows and Linux too, and macOS-only releases (Windows and Linux skip a release without their
  installer).

## What's new in 0.1.34

A Mac fix. On macOS 27, Project Away could quit by itself a few seconds after it started, with nothing in
crash.log (macOS wrote a crash report instead). The menu bar icon was being updated from a background thread, and
macOS now stops any app that does that. Icon, tooltip and menu changes now always happen on the main thread.

## What's new in 0.1.33

A Mac fix. In 0.1.32 the hotkey or click listener could die at start-up with `KeyError: 'AXIsProcessTrusted'`
(two start-up threads asked PyObjC for the same macOS name at once). The app now looks it up once, first, so
both listeners start every time.

## What's new in 0.1.32

A smoother first run, mostly on a Mac.

* **A setup window on first launch (macOS, Linux).** The first start downloads the models (~1.6 GB). It
  used to do that with no window and no menu-bar icon, so the app looked dead; now a window shows what is
  downloading with a progress bar, and says where to find the icon when it is done.
* **No more Script Editor on a Mac.** Notifications sent the way an unsigned Mac app can send them are
  credited to Script Editor, and clicking one opened Script Editor. Project Away now shows its messages in
  its own small window.
* **Permissions explained (macOS).** Without Accessibility and Input Monitoring, macOS silently ignores the
  pointer, clicks, typing and hotkeys. The app now checks both at start-up, lets macOS ask for a missing one,
  says what to allow, and the menu has *Allow pointer and keyboard control...* to open the right page.
* **Install steps on every release page.** Each release now ends with how to install on Windows, Mac and
  Linux, including the one Terminal line an unsigned Mac app needs.
* **The release build tries the real menu.** The self-test the release workflow runs inside each finished
  app now builds the menu-bar / tray menu, so a crash like 0.1.29's fails the release instead of reaching you.
* **Smaller fixes.** Two dictation stops at the same moment no longer run Whisper twice, and a downloaded voice
  file is checked by its SHA-256, not only its size.
* **Still untested on a real Mac:** the setup window, the message window and the permission prompts (the
  Mac build is CI-tested; the windows need a desktop).

## What's new in 0.1.31

* **The app starts again.** 0.1.29 and 0.1.30 crashed while building the
  menu-bar / tray menu ("Failed to execute script 'away_entry'"), so no
  icon appeared. First seen on a Mac. The menu code is shared by every
  system, so Windows and Linux builds of those two versions are very
  likely affected too. Two menu entries (Guided first run, Calibrate
  tracking) also did nothing when clicked.
* **A test that would have caught it.** The tray menu is now built with the
  real `pystray` library in the tests, not a stand-in.
* **macOS: one copy of the FFmpeg device library, not two.** The Mac app
  shipped two (one inside PyAV, one inside OpenCV), which macOS warns can
  cause "mysterious crashes". PyAV, which faster-whisper only uses to read
  audio files (Project Away passes audio as arrays), is left out of the
  Mac app. The release build checks that exactly one copy remains.
* **Still untested on real hardware:** the rest of the macOS start-up after
  the menu (the tray icon itself, camera and microphone permissions), and
  macOS shows its own prompts for Accessibility and Input Monitoring
  (Settings > Privacy & Security) before hand and keyboard control work.

## What's new in 0.1.30

* **A repo-wide bug audit, fixed.** About 70 confirmed bugs across Agent
  Link, the config loader, the app, voice and tracking, each with a
  regression test (`tests/test_v0130_audit_fixes.py`).
* **Agent Link holes closed.** Agents can no longer send the undo-only
  "restore" operations (they wrote any setting, shell commands included,
  past every check). Previews are true dry runs: nothing is saved,
  deleted or started before you say Yes. A junk `Authorization` header no
  longer lifts the PIN lockout, an expired one-hour access token no
  longer comes back to life when a link keeps the session going, rotated
  logs are redacted, and inbox messages never reach a different agent
  that only shares a name.
* **Importing a bindings file never turns shell commands on.** That stays
  your own switch.
* **Config mistakes give a clear error, not a crash.** An empty section,
  a number in quotes or a bad `hands.cursor.active_region` now say what
  is wrong.
* **Your settings file stays yours.** The app no longer saves its live
  config (with the camera calibration and per-app tuning mixed in) over
  config.yaml. `away uninstall --keep-config` keeps config.yaml on macOS.
  A changed gestures on/off hotkey applies without a restart.
* **Smoother tracking.** With two cameras the cursor keeps its speed when
  only the second camera sees your hand; GPU face tracking notices a
  second person; a pinch held when you pause no longer clicks on resume;
  `click <name>` no longer flicks back.
* **Voice.** A fan or music no longer produces endless 15-second
  utterances; a message queued while the voice goes idle is spoken;
  vocabulary replacements with backslashes (`C:\Users\...`) work;
  "twenty twenty four" becomes 2024 with numbers as digits; your own
  48/64 px pointer is no longer shrunk by the big cursor.
* **Release workflow.** A manual run no longer publishes to PyPI or breaks
  the Linux packages with a branch name as the version.

## What's new in 0.1.29

* **A full security audit, fixed and merged.** Every finding from the
  October security audit program is now on main: 14 fix PRs plus the
  integration pass that rebased them onto each other, with zero PRs left
  open. Each fix carries a regression test that fails on unfixed code,
  and every merge was verified against green CI before the next one
  landed.
* **Ingress trust is per-request, not a global switch.** Cloudflare
  quick tunnels now get a dedicated loopback server, so the relay port
  and the tunnel port are separate; the tunnel's connecting-IP header is
  honored only on tunnel ingress and only as a single IP literal. Rate
  limits and lockouts are keyed by ingress too.
* **The step budget counts reserved steps.** The remaining-steps number
  agents see now subtracts steps already reserved, so a budget can no
  longer overspend through reservations.
* **Undo tells the truth about partial progress.** Undo now reports
  per-step progress: fully undone, partly undone with progress kept, or
  retryable when nothing actually applied. A half-applied scroll (one
  axis applied, the other failed) is marked uncertain, never retried, so
  it cannot double-apply. After a restart a partly undone entry stays
  visible but is not re-offered; nothing double-applies.
* **Stop means stop, even while a prompt waits.** Open-palm stop and
  voice stop-words now fire while an approval prompt is pending, and
  Shift+Space no longer slips past the confirmation ladder on a focused
  Pay/Submit button.
* **Redaction is fail-closed.** Authorization and authentication keys
  are redacted everywhere, including nested structures, and turning the
  audit trail off now purges the session files and thumbnails even when
  the host-side clear fails.
* **Supply chain pinned.** Every third-party GitHub Action in the CI
  and release workflows is pinned to a commit SHA, and a docs contract
  test now checks the README tool table against the registered tools,
  so the docs cannot silently drift from the code.
* **Still untested on real hardware:** UIA exact-bounds hit-testing on
  the Acer, mic reconnection, and the live Cloudflare tunnel paths.

## What's new in 0.1.28

* **Agents that drive your PC got sharper.** Several computer actions now run in one call instead of one round
  trip at a time (#43), and after each action the agent sees what the desktop actually looks like (which window
  is in front, what has focus), so it can tell when a click missed and try again instead of guessing (#42).
  The Windows key now opens Start reliably for agents (#48), and opening an app verifies it really opened (#67
  follow-up in #48's batch).
* **A safety-gated shell for agents (opt-in).** Agents can run a small allowlist of read-only system queries
  (device status, logs, process lists) without full freedom; anything destructive, network-facing, or touching
  credentials still asks you first, and every invocation is logged (#67).
* **Camera diagnose is faster and speaks agent.** A quick-triage mode checks each camera on its remembered
  backend and mode only, skipping the minute-long sweep (#58), and the full diagnose now returns structured
  per-camera results (which backends opened, at what fps, driver state, verdict) instead of prose the agent
  had to parse (#47).
* **Clearer control states.** When you take over from an agent, a slim banner stays on screen with
  [Let it continue] and [Stop], instead of the overlay vanishing with no explanation (#51). A new
  "who looked at me" history shows which agent used your camera or screen and when (#62).

## What's new in 0.1.27

* **Talking to your live agent works again with the camera on.** "Hey <name>" is no longer ignored when the face
  gate cannot see your face, a reply you start inside the listening window is no longer typed out after the window
  closes, the live agent stays connected after Agent Link changes, and the spoken language is kept (#40).
* **Voice Studio (optional).** Make a custom voice from a short recording of your own (3 to 30 seconds, with the
  speaker's permission), stored only on your PC, with an easy way back to the preset voices. Conversational mode
  also handles talking over the agent more reliably (#39).
* **Docs.** The detailed public signing and Store setup guide was removed; the short code-signing policy stays (#38).

## What's new in 0.1.26

* **A steadier cursor with eye or head tracking on.** With head or eye tracking switched on, the cursor could shake
  because more than one part of the app was moving it at the same time. Now only one source moves the cursor at a
  time (your hand, or your head and eyes), so it stays still when you do.
* **More time to talk after "Hey <name>".** Settings → Voice & input → *Keep listening after "Hey <name>"* sets how
  long it waits for your message (3–30 seconds, 8 by default), with an optional short sound when it starts listening.
* **Conversational mode.** Turn it on and, after the agent answers, just keep talking: no wake word needed. Say
  "stop" or "that's all", or stay quiet, to end the conversation. Talk over the agent and it stops and listens.
  It is off by default. See *Talking back and forth (conversational mode)*.
* **Faster replies.** The agent notices sooner that you have finished speaking, plain questions skip an extra step,
  and the voice stays ready, so the first spoken word comes much sooner (about 1.9 s instead of 4.3 s in our test
  with stand-in models; real times depend on your PC and model).

## What's new in 0.1.25

* **Cookie's fix.** Opening an agent's window for a session that was never set up (seen when two copies of the app
  fought over the same folder) used to crash with a long error. It now says plainly what is missing ("generate a
  pairing link first") and stops cleanly.
* **Newer models, if you want them.** Settings → Performance → *Newer models (optional)* offers the 2026-10 speech,
  voice, wake-word and cleanup models, with *Test my PC* to pick Light / Balanced / Best. Nothing changes until you
  choose one: the default models are the same as in 0.1.24. See *Newer models (optional)*.
* **An optional live agent.** Project Away can run its own small agent that answers you by voice, using free models
  or your own API key, with a daily budget you set. It is off until you turn it on. See *Live agent (optional)*.
* **A Microsoft Store build.** The release also builds a Store package (MSIX), and a Store copy is updated by the
  Store instead of by Project Away.
* **Agents stay connected.** An agent holding its connection open no longer shows as "not connected" after a
  couple of minutes, long waits stay under Cloudflare's time limit, and the example client reconnects and catches up
  by itself.
* **Live calibration and a steadier cursor.** *Calibrate tracking* (tray, Settings → Getting started, or
  `away calibrate`) watches your hand for a minute, measures how much it shakes, how far you reach and how you pinch
  on this camera, and shows the cursor path before and after. The cursor no longer saves up small moves and jumps
  15-20 pixels at once, follows fast moves more closely and holds still when you stop.

## What's new in 0.1.24

* **Safety hardening.** Fixes from an outside security review: an agent's Undo needs a live permission, stopping or taking over interrupts a running drag or typing and lets go of the mouse button and keys, unclear clicks and shortcuts ask first, a new *Share my logs and recordings* permission, and the Windows secure-desktop check fails closed.
* **GPU tracking.** Hand and face tracking can run on the graphics card (ONNX Runtime with DirectML on Windows), falling back to the processor when that does not work. See *GPU tracking*.
* **Self-test.** One click checks cameras, tracking, voices and the pointer and sends the report to your connected agents. See *Self-test*.
* **Links that survive restarts.** A remote agent can come back after Project Away restarts or the PC reboots without pairing again. See *A link that survives restarts*.
* **Agents stay connected.** "Keep this agent connected" gives an agent its own token that lasts 90 days by default (30 days or never are the other choices), and you can take it back any time. See *Keep this agent connected*.
* **Check my PC.** A guided two-minute check of what really works on your PC (cameras, tracking, voices, takeover timing, the link). The report stays on your PC unless you press *Send to my agents*, and then only agents allowed to *Share my logs and recordings* get it. See *Check my PC*.
* **Stop everything, one action engine.** Everything Project Away does with your mouse and keyboard now goes through one place. *Stop everything* (tray menu, hotkey, open palm or saying "stop") cancels whatever is running (a gesture drag, a shortcut, dictation or an agent) and lets go of any held button or key. When you move while an agent is acting, you win.

## Changes in v0.1.23

v0.1.23 fixes what the v0.1.22 crash log and the user's PC showed (NVIDIA Broadcast holding the built-in camera,
three app copies at once, a mouse pointer that stayed big, choppy tracking) and adds natural voices and a model list.

* **Security: the local Agent Link server refuses web pages.** A `Host` header that is not this PC (localhost,
  127.0.0.1, [::1]) or the active secure / backup link is refused (DNS rebinding); a state-changing request with
  `Origin: null` or another site's origin is refused (it used to accept `null`); POST / PUT / PATCH must be JSON (no
  `text/plain` or form posts, which a browser sends without asking). The bearer token is still required.
* **Groq and similar servers work for Smart cleanup.** Requests to OpenAI-compatible servers now send
  `User-Agent: ProjectAway/<version>`; Groq answered 403 without one.
* **Backup link without Cloudflare** (localhost.run, then Pinggy, over SSH) in Settings → Agent Link and the CLI,
  for when Cloudflare blocks an agent. Agents are remembered, the inbox survives a restart, and "Sent to Claude" /
  "not connected" are spoken.
* **One app at a time.** A second launch opens the running app's Settings instead of starting another copy
  (crash logs showed three or four copies within seconds).
* **The mouse pointer no longer stays big.** The big cursor never takes its own enlarged size for your original,
  shrinks back at once when gestures pause, re-enlarges only after 1.5 s, checks that the restore took and offers
  **Reset cursor size to normal** (tray, Settings, `away cursor reset`).
* **Smoother pointer on a slow camera.** The pointer moves 120 times a second (`hands.cursor.output_hz`), gliding
  to each new hand position and holding still when frames stop, instead of jumping once per camera frame.
* **NVIDIA Broadcast is never opened as a fallback while the built-in camera is set up** (opening it made
  Broadcast take the built-in camera), and a background camera check never opens it. Camera opens try the formats
  the camera reports (WinRT lists them; "Element not found" moves on to the next one).
* **Which app has the camera** ("Your built-in camera is being used by NVIDIA Broadcast") from Windows' privacy
  records, with **Retry** and **Turn off**; a camera that keeps failing is retried after 5, 15 and 60 minutes, then
  waits for Retry or a change in the camera list. With no camera working at all, retries stay frequent.
* **Busy PC / choppy hints.** "Your PC is busy (NVIDIA Broadcast 40%), so gestures may be choppy" in the tray;
  health and `away cameras diagnose` list the five busiest programs. A camera removed in Settings stops at once.
* **No flicker at the edge of the attention gate**: arming uses the lower threshold and falls back to idle only
  after 0.5 s; auto-pause (physical mouse use) ends after 0.5 s of quiet.
* **Tray stability**: every tray icon update is serialized and guarded (Windows COM errors in pystray), the tray
  thread is a single-threaded COM apartment, and crash.log labels helper windows and tags handled Windows
  exceptions as "handled (not a crash)" instead of counting them as crashes.
* **Natural voices** (Settings → Voice & input → Voice): Natural (Kokoro, five voices), Light (Piper), Windows
  natural, or the classic system voice, with Preview and a one-time Download. A voice that cannot play falls back
  to the next one silently. The download includes espeak-ng and phonemizer, which are GPL-3.0: they are fetched
  only when you press Download, the picker says so first, and they are never in the installers.
* **Voice Studio custom voices** (Settings → Voice & input → Voice → Manage custom voices): import a 3–30 second
  PCM WAV, name the profile, identify whose voice it is, and confirm you have permission to synthesize it. Pocket TTS
  caches a reusable local `safetensors` voice state; Qwen3-TTS requires the reference transcript and keeps its
  derived prompt in memory. Both are optional local runtimes, never bundled in installers. If a clone cannot load
  or fails during speech, the existing Kokoro → Piper → Windows → classic fallback chain remains available.
  Delete a profile to remove its WAV, metadata and cached state. Never clone another person's voice without their
  informed permission.
* **Settings → Models** and the online model catalog (see *Models*).

## Changes in v0.1.22

v0.1.22 fixes what Agent Link showed on the user's real PC after v0.1.21, and adds talking to your agent.

* **Videos are not typed any more.** Lines from a YouTube video in the background were typed ("It runs in the
  blood.", confidence 0.47, mouth never seen moving). When the mouth moved in less than a quarter of the
  utterance (`voice.strict_motion_ratio`, 0.25), the words need a confidence of 0.7 (`voice.strict_confidence`) at
  any length. On Windows Project Away also sees when another app is playing sound (the per-app audio meter, through
  pycaw); then your mouth must be seen moving, however clear the words are (`voice.other_audio_needs_mouth`).
* **The agent's voice is not typed.** "Can you hear me now?", spoken by the agent, was transcribed and typed. The
  microphone now ignores everything while the computer speaks and for 0.7 s after.
* **No typing while the camera is borrowed.** The "no face frames during speech (CPU busy?)" allowance now only
  applies when the camera really kept delivering frames and nobody else had it. While a camera check or Settings
  has the camera, speech is not typed and a notice says why (`face.gate_when_camera_busy: allow` types anyway;
  Settings → Voice).
* **Readable camera checks.** NVIDIA Broadcast's `[VCAMDS]` driver messages are collapsed into one line ("hid 812
  camera-driver messages"), virtual cameras are skipped unless you name one (or pass `--include-virtual`), and the
  whole check stops after 60 seconds (`--budget`).
* **`get_screen monitor=0`** used to return the whole desktop silently; it is now an error that lists the monitors
  (they are numbered from 1).
* **`notify_user` / `ask_user` accept `message`** as another name for `text` / `question`.
* **New link** in Settings → Agent Link starts a fresh secure link without disconnecting anyone, for when Cloudflare
  blocks one agent on one address (it answers 403 to everything).
* **Talk to your agent.** "Hey <agent name>, ..." or the summon gesture sends your words to that agent's inbox,
  with per-agent wake words, a default agent, an optional wake-up webhook per agent and a "Sent to Claude"
  confirmation (see *Talk to your agent*). New `inbox` MCP tool, `/v1/inbox` and `away://inbox`.
* **Old crash notices can be dismissed.** Settings shows "an unexpected error was logged last time" with **Open
  the log** and **Dismiss**; agents get the crash.log tail from `diagnostics action="logs"` (`crash_log`).

## Changes in v0.1.21

v0.1.21 fixes what the first real-PC run of v0.1.20 showed (three monitors on a 5206x1080 desktop, JoyCam, HD User
Facing and NVIDIA Broadcast).

* **Agent messages tell the truth.** A message that never appeared on screen used to answer `shown: true`. The
  message window now starts like a normal window (it was started with a "no window" flag, and from the installed
  app it inherited PyInstaller's environment), reports back when it is visible, and if it cannot appear a tray
  notification is shown instead. Problems go to `away.log`.
* **Agents can talk to you.** Built-in text-to-speech with the computer's own voice (Windows voice, macOS `say`,
  Linux `spd-say`/`espeak`), a `speech:` section (on/off, read every message, rate, volume, voice) and `speak` on
  `notify_user` / `ask_user`. The Windows installer's self-test now checks the Windows voice.
* **Camera checks are found again.** `get_job?job_id=82557239` answered "unknown check": the number arrived as a
  number and each request had its own list. Ids are strings, the list is shared, results are kept for a while,
  `id` works as well as `job_id`, and "unknown" (404) is told apart from "expired" (410).
* **The camera comes back after Settings.** When a Settings preview (Gesture Studio, Tuning, gesture test) stops or
  freezes, Project Away takes the camera back within seconds instead of leaving gestures paused; the tray and agents
  say who has the camera ("Settings (Gesture Studio) is using the camera").
* **JoyCam at full speed.** A camera that keeps YUY2 when asked for MJPG is asked again with the size set first; a
  mode that only reaches 10 fps (720p YUY2 over USB 2) is used only if no smaller mode reaches 24 fps, and the best
  mode is remembered for the next start.
* **No more stray "uh".** Always-on dictation no longer types filler sounds, and when the face gate let speech
  through without seeing the mouth move, a short transcript ("Dikontak") needs a confident recognition. Voice
  commands such as "scroll down" still work.
* **Agents can read your screen.** `get_screen` takes `scale`, `monitor` and `region`, lists the monitors, and
  `from_image` clicks land correctly in a zoomed view (see "Seeing the screen").
* **15 agent tools instead of 37**, grouped with an `action`; the old names keep working over REST and `/v1/rpc`.

## Changes in v0.1.20

v0.1.20 turns Project Away into **the bridge between you and your AI agents**, and makes everyday hands-free use
easier for people who are not technical. Everything below is new in this release; the sections above have the
details, and "Verified vs untested" says honestly what has and has not been tried on real hardware.

**Agent Link: connect any AI agent.** Claude, ChatGPT, Cursor or anything else can now talk to Project Away,
through MCP (on this PC or over a private link) or a plain REST API. Connecting is a 3-step wizard in Settings →
Agent Link, and nothing connects until you press **Allow** on your own screen (with a click, a thumbs up or by
saying "allow"). You choose what each agent may do in plain words: see your gestures, see your camera or screen
only when you allow it, change your settings, or use your computer. Your agent can ask you quick questions that
you answer with a thumbs up or down, a finger count or your voice, and tell you when something is done. When you
let it use your computer, a bright border shows it is working; touching the mouse or keyboard, or making a
gesture, pauses it at once, and **Ctrl+Alt+Esc**, saying "stop" or an open palm stops it. It never types into
password boxes and asks before anything like Send, Pay or Delete. Agents can also tune Project Away to how you
like it (a slower cursor, fewer accidental right-clicks): they ask first by default, every change is listed with
who made it and why, and **Undo** puts it back. Agents can also manage your custom gestures and shortcuts and
see when your arm looks tired. **Disconnect all** ends every connection at once. See "Connect your AI agent".

**Gesture Studio: teach your own gestures.** Settings → Gesture Studio replaces the old "Test gesture" tab. Show a
new gesture 15 times, then choose what it does (a key, a click, some text, an app, a website or a voice action).
Practice mode lets you try it safely first, **That was wrong** teaches it what not to react to, and you can mark
parts of the camera picture where gestures are ignored (your coffee cup, your keyboard). The guided first run
now includes it. Recordings are hand points only, never pictures, and stay on your PC.

**Shortcuts: show it once, repeat it with a word or a gesture.** Press **Record a shortcut**, do the clicks and
typing yourself (pinch-clicks and dictated text count too, so it works hands-free), then give it a phrase or a
gesture. Esc, a mouse move or "stop" halts a running shortcut, password boxes are never recorded, and **Edit
steps** lets you tidy it up.

**Smart pointer (Windows).** The pointer is gently drawn to buttons and links and holds still over them, so a
shaky webcam picture doesn't make you miss. Say **"click Save"** or look at something and say **"click that"**;
if two things share a name, numbers appear and you say the number. An optional **Smoother cursor** predicts your
hand's movement (off by default until it has been tried with real webcams).

**Attention & comfort.** A friendly guided first run (find your camera, sit comfortably, a 2-minute practice
where nothing is really clicked) opens on the first start and from Settings → Getting started, now the first
tab. Optional switches: **Only respond when I'm looking at the screen** (resting your hand or turning away
clicks nothing), **Switch to head control when my arm is tired**, gentle tired-arm notes and break reminders.
The Settings tabs are reordered for new users: Getting started, Bindings, Gesture Studio, Shortcuts, Voice &
input, Agent Link, Cameras, Tuning, Performance.

**Smart cleanup and My words.** Dictation now drops "um"s and repeated words, understands "no wait, make it
Tuesday", and adjusts its tone to the app: casual in chat, tidy in email and documents, word for word in code
editors and terminals. The optional **Smart cleanup** switch adds a small local AI model (Qwen2.5, Apache-2.0)
for proper punctuation; in the Windows and Linux apps one **Download** button fetches the model and a pinned,
SHA-256 checked CPU engine (llama-cpp-python), tested in a separate process before it is used (on a Mac, use
Ollama). If the model is ever slow
the basic cleanup is typed instead, so you never wait. For a GPU, use Ollama. **My words** is your own word list
for names and terms ("add Jonie to my dictionary", "correct Jonnie to Jonie"); fixes you make by hand are learned
too. Everything runs on your PC.

## Changes in v0.1.19

**Cameras: WinRT MediaCapture backend, `away cameras diagnose`, retries that back off.** Built-in cameras that
OpenCV's DirectShow and Media Foundation cannot open (the reported Acer "HD User Facing") are tried through
WinRT `MediaCapture`, the API the Windows Camera app uses (`hands.camera_backend: auto|dshow|msmf|winrt`; pywinrt
packages in the `[winrt]` extra, part of `[all]` and bundled in the Windows installer). `away cameras diagnose`
(and **Diagnose** in Settings → Cameras) lists every camera x backend with its native formats and the fps each
mode really delivers. A failing camera is retried with a back-off and stops after `hands.camera_retry_limit`
failures with one notice; **Retry cameras** in the tray and in Settings probes again at once. MJPG is reported
honestly (read back after setting it). See "Multi-camera" above. The Windows installer drops pywinrt's bundled
`msvcp140.dll` (an old 14.29 copy that made onnxruntime crash when it loaded first) and the backend preloads the
system VC++ copy before importing pywinrt.

**Auto-centering, head tracking, eye tracking and the screen map**, plus an opt-in learned gaze model and a Models
list in Settings → Performance. See "Auto-centering, head tracking and eye tracking (v0.1.19)" above. New voice
commands: "center", "look here". New CLI: `away gaze calibrate|test|clear|status`, `away gaze model
install|status|remove`.

**Settings → Tuning redesign.** Sliders grouped in collapsible sections (Cursor, Clicks, Scroll, Gestures, Face,
Head & eyes, Voice, Other) with plain-language names, help lines, units and per-slider reset; Precise / Balanced /
Fast presets, a master Sensitivity slider, Undo, **Save as profile...** (per-app hand and face tuning under
`tuning:` in a bindings profile, applied live when that app is focused), a live view with gauges against the
thresholds, and auto-tune for the pinch, auto-scroll thumb fold and palm-scroll depth. See "The Tuning tab" above.
The 28 auto-centering, head and gaze sliders (`hands.cursor.autocenter.*`, `hands.cursor.head.*`, `gaze.*`) sit in
**Head & eyes**; presets and the master Sensitivity slider do not touch them. Per-app profiles may tune the
auto-centering and head sliders (they are hand-cursor settings); `gaze.*` stays global, like voice and cameras.

## Changes in v0.1.18

**Experimental iPhone face source.** `face.source: webcam|iphone|auto` can take ARKit blendshapes from the free
Live Link Face app over Wi-Fi (UDP) instead of the webcam, with `away iphone listen|compare` to check the link and
an automatic webcam fallback when the phone goes quiet. Unit-tested with synthetic packets and a UDP loopback;
untested with a real iPhone. See [docs/iphone.md](docs/iphone.md). The repository now ships an MIT `LICENSE` file
matching the package metadata.

## Changes in v0.1.17

**Honest temporal gesture evaluation.** Training the temporal gesture model now keeps separate train, validation and
test splits, grouped by `session_id`/`subject_id` so frames from one recording never land on both sides. With fewer
than 3 recording groups no recorded holdout score is reported (a warning explains why). **The learned gesture model
stays opt-in after calibrate:** `away calibrate` prints the metrics but no longer turns on
`hands.gestures.use_model`; review them, test on real gestures, then enable it yourself.
