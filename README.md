# Manprot Harness

Run [MP-02 40801](https://huggingface.co/Manprot/MP-02-500M-40801) on your own computer. Each chat has a workspace for files, a conversation history and versions of edited replies.

**[Download for Windows x64](https://github.com/surelynotvain/manprot-harness/releases/latest/download/Manprot-Harness-windows-x64.zip)** · **[Download for Linux x64](https://github.com/surelynotvain/manprot-harness/releases/latest/download/Manprot-Harness-linux-x64.tar.gz)** · [Checksums and release notes](https://github.com/surelynotvain/manprot-harness/releases/latest)

## Getting started

1. Extract the whole archive. On Windows, use a short path such as `C:\Apps` and open **Manprot Harness.exe**. On a recent Linux desktop, open the extracted folder in a terminal and run `./launch.sh`. Run `./install-desktop.sh` for an optional application menu entry.
2. Select **Download** on the first screen. The harness fetches about 987 MB from Hugging Face, verifies the three model files and loads MP-02. Both portable builds include Python, Qt WebEngine and CPU PyTorch. No API key is needed.
3. Start a chat. **Web** is on by default and lets MP-02 send search queries and fetch pages. Switch it off for offline conversations. Chats and files stay under `~/.manprot-harness`. Connecting a provider sends context to that service. Preparing a training ZIP is local. The separate `/send-data` command makes a public submission after confirmation.

Already have the checkpoint? Open the app once, close it and run `python run.py` from the downloaded MP-02 40801 model folder. This uses those files directly. Each launch remembers the current app location for the model runner.

**Platform support.** Windows supports chat, file editing, previews, web tools and local export. Running generated commands and syntax checks requires Linux with bubblewrap, prlimit, unprivileged user namespaces and a user systemd instance. If isolation is unavailable, commands stay disabled. On Linux use a desktop with glibc 2.39 or newer, Qt's X11 or Wayland dependencies, NSS, libxkbcommon and graphics libraries. The CPU builds do not require a GPU.

## Run from source

Install uv and use Python 3.12. The locked environment includes the CPU runtime. From this repository run `uv sync --locked`, then `uv run python harness.py desktop`. Linux can also use `./launch.sh`. For GPU inference use a separate environment with the appropriate PyTorch build.

To build both packages on Linux x86-64, install uv, MinGW-w64, ImageMagick, zip, tar and gzip. Run `packaging/build.sh` in a clean checkout. It archives the current commit and writes both packages and SHA-256 checksums in `dist/`. The staging directory remains under `build/` for testing.

## Desktop app

Minimize, maximize or restore, and close are at the top right of the chat header. Drag the header to move the window, double-click it to maximize or restore, and drag an edge or corner to resize.

The desktop window uses Qt WebEngine for the bundled interface. The model runs in its own process and communicates through private pipes. Desktop mode opens no browser tab or HTTP port. Closing the window shuts down the worker. The model, tools and settings are shared with the optional web page and the line mode. Use one mode at a time for the same chat.

In Linux System Monitor, end **Manprot Harness** to close the desktop app. The window, **Manprot Model** worker and Qt helpers share an application group. Sandboxed commands keep their own resource limits and stop with the group. A forced kill can discard an unfinished reply.

### Around the window

Chats are on the left, with a search field above them (**Ctrl+K**). **Ctrl+B** hides the sidebar, **Ctrl+N** starts a chat (**Ctrl+Shift+O** in a browser), **Ctrl+,** opens Settings and **Esc** stops a reply. Below the text are **+** (add a text file, choose how much the model remembers), **Web**, and the model with its device. Files can also be dropped on the window. Type `/` for the remaining commands. **Files** at the top right lists the chat's files, with a preview for HTML pages.

Steps the model takes with its tools fold into one line. Open it to see what was written, run or read.

### Replies and files

You can open, create, and rename chats while the model loads or the harness tests the speed of this computer. **Cancel** beside the model name stops loading and brings back the model from before; **Unload** in the model menu frees its memory. Messages sent during setup wait in the current chat. To switch chats before a queued message runs, press **Stop** or **Esc**. The message returns to the composer and model setup continues.

During generation, **Stop** or **Esc** interrupts the reply, including tool arguments, website drafts and automatic retries. If a model operation or a tool is already running, **Stopping…** appears until it returns. You can copy partial text before leaving the chat. The unfinished turn stays out of saved history.

The sidebar groups chats by the time of their last saved exchange. Opening, renaming or rating a chat keeps its position. Use **Copy** under a prompt or response to copy its original text, including Markdown. The pencil under your prompt opens the editor. Choose **Send & regenerate** (Ctrl+Enter) to submit the change. An edit is always sent as text, even when it begins with a slash. Below each saved answer you can like or dislike it, press the same button to undo your rating, or regenerate it.

Regeneration starts a new version at that prompt. It uses the active model and memory setting, with an independent copy of the chat’s **current** regular files. It does not roll the files back to an earlier date. The original conversation, later messages and ratings stay intact. If you stop the retry or it fails, the original chat reopens.

All versions share one sidebar entry. Use the arrows beside **1 / 3** under the affected reply to switch versions. The first answer is version 1. Continuing the chat adds messages to the selected version. Deleting the sidebar entry removes all its versions and their files after confirmation.

### Developer mode

**Settings → Developer → Developer mode** shows what is still being worked on. It is off by default, and everything below is hidden then.

- **Thinking.** Low or medium, under the message box. MP-02 usually answers better without it.
- **Agent Beta** works on the files of the chat; the row above the message box switches between Chat and Agent. See below.
- **Dungeon** is a list of text adventures of its own in the sidebar. You write how the story begins. Then **Take a turn** with *Do*, *Say*, *Story* (the next lines, in your words) or *Guide* (what should happen), or press **Continue**, **Retry**, **Edit** or **Erase**. Typing starts a turn; a double-click on any part edits it. Settings → Dungeon has the length of each part, **Blur names** (a name shows when you point at it) and **Persistent world**, which notes health, items, companions, places and people by fixed rules and tells them to the narrator. It understands stories in English, and every note can be changed by hand. Adventures use no tools or web and never become training data.
- **Linux test ground** gives the model a small Fedora Linux for its commands. See *Linux test ground* under Web page.

### How Agent mode works

MP-02 plans poorly on its own, so the harness (`agent.py`) plans what the request and the folder make clear:

1. It reads the files the request names.
2. For each file to create or change, the model writes the contents as an ordinary code block, which it does much better than inside a tool call. The harness saves it.
3. Python, C, JavaScript, shell and JSON files are checked for syntax. A program is run when the request asks for that or when it should print something.
4. If a check fails, the model tries again with more variation, up to four attempts in all, and starts no new one after a minute. After a failed fix the original file is put back. A new version that would drop functions or most of a file is not used unless the request asks for that.
5. The closing message is written from the results: what was saved, what it printed, or what still fails.

Other requests go to the model step by step. A connected provider always plans for itself.

**A program that runs can still be wrong.** The harness shows what it printed but cannot tell whether that is what you wanted. `tests/agent_tasks.py` measures this mode with the real model: 10 small tasks used while building it and 10 held out, each run five times (2026-12-22, MP-02 40801). The held-out result was measured once, shortly before the last safety checks and time limit were added.

| | Before | Now |
|---|---|---|
| Tasks used while building | 5 of 50 | 27 of 50 |
| Held-out tasks | 0 of 50 | 22 of 50 |

Reading a file, small edits and simple fixes mostly work. Programs with some logic, counting, and exact formats often do not.

### The model's own files

`~/.manprot-harness/model` holds Markdown files that tell the model who it is and what it knows. They are made on first use, and you can edit, add or delete them (**Settings → Chats → Open folder**). To the model they sit next to the files of the chat, so `ls` shows:

```
Soul.md            who the model is and how it talks            in every system prompt
Manprot.md         where to find what                           in every system prompt
current-sandbox/   the files of this chat                       the only place it can write
knowledge-base/    facts, one subject per file
skills/            how to do a kind of task
utilities/         tools that are not files: the calculator
```

The system prompt has the first 1,500 characters of `Soul.md` and `Manprot.md` and the path and title of up to 40 other files. Changes count from the next message. Dungeon mode does not use these files.

MP-02 rarely opens a file by itself. When a question has most of its words in one part of a `knowledge-base` file, and at least one of them in its title, a heading or the file name, the harness opens that part and asks the question together with it. So give each file a clear title, use headings, and keep facts in short sentences. A question that names a skill opens the matching file in the same way. "What files do you have?" is answered from the folder. In Agent mode, drafts of programs do not use the skills yet. A connected provider gets the same prompt and opens files itself, so what is in them is sent to that provider.

These files are not part of `/send-data`: a saved chat keeps only the standard prompt, and a chat in which the model opened a file you wrote is skipped. The model can still repeat something from `Soul.md` in a reply, so read the preview. The training data ZIP does include what the model read.

### Training data

Open **Settings → Your data** and choose **Prepare ZIP**. Review the counts and select **Save ZIP**. The app processes all saved conversations on this computer, including chat versions, connected-provider conversations, recorded reasoning, tool calls and results. Empty or unreadable chats are counted as skipped. The export never invokes a model or uploads data. Only the saved copy is intended for sharing. The temporary ZIP is removed on normal shutdown.

**The recipient can decode token IDs.** Automatic redaction covers common credentials, addresses and machine identifiers but can miss sensitive text. Files, titles, session IDs, private settings and account information are excluded as separate fields. Anything quoted in a message or tool result may remain. Send the archive only if all included conversations are safe and permitted to be shared and used for training, including any external model outputs. The command `/send-data` is a separate public sharing workflow.

Extract a ZIP into its own directory to use with the existing MP-02 SFT trainer. The archive contains the following files.

- `meta.json` records the tokenizer digest, special IDs, dimensions, counts and checksums. The tokenizer path is relative to the repository root.
- `train_ids.bin`, `train_mask.bin`, `val_ids.bin` and `val_mask.bin` are 4,097-wide uint16 token rows and uint8 assistant masks for a 4,096-token training sequence. Liked and unrated answers are supervised. Disliked answers and repeated history are masked. Long conversations use overlapping windows with masked overlap. Related versions stay in the same split.
- `conversations.bin` contains every tokenized conversation, including negatively rated turns. `conversations.json` contains anonymous groups, offsets and lengths in uint16 tokens. Turn starts are relative to the conversation. Votes are 1 for like, -1 for dislike and 0 for unrated.

One trainable group yields training data only. Add independent validation data before using the training launcher. An archive with no trainable answers still carries the feedback. No training is started by the app.

## Web page

`launch.sh web` runs the harness as a page on this computer. It is the same harness: the same sessions, tools, workspace and settings.

```bash
./launch.sh web                      # opens http://127.0.0.1:8420/ in your browser
./launch.sh web --continue           # reopen the latest chat
./launch.sh web --no-browser --port 9000
./launch.sh web --device cpu         # or gpu; the default measures both and takes the faster
```

If the harness restarts, the page reconnects by itself.

Settings has these tabs:

- **Models.** The models on this computer, which one is in use, and buttons to switch or remove one. Switching unloads the old model first, so two are never in memory at once; if the new one fails to load, the previous one comes back. If you use Manprot Lab, the model it trained on your chats is listed first as **MP-02 trained in Lab** (`~/.manprot-lab/learn/latest.json` names it; its entry stays the same from round to round). It is not published and cannot be removed here.
- **Discover.** Every public Manprot model on Hugging Face, newest first, read without an account or token. Models this harness can run (MP-02 checkpoints) can be downloaded; the others are listed with the reason they cannot run here (another architecture, a game agent, settings this version does not know). A download can be stopped and continued; each file is checked against the checksum Hugging Face publishes for it (and the two current models against checksums pinned in the code), and a file that does not match is deleted. The model chosen last time is loaded at the next start. Downloads are kept in `~/.manprot-harness/models`. Models show as "MP-02 40801"; the full name is in the tooltip.
- **Runtime.** The engine that runs the model (PyTorch, its version and whether it uses an AMD or NVIDIA GPU or only the processor), the device in use and its measured speed. The first start tests the speed of this computer: each number format the GPU supports, and the CPU. It keeps the fastest and remembers the result in `~/.manprot-harness/device.json` for every model of about the same size. This changes nothing in a model; here you can force GPU or CPU or measure again. If the 16-bit format ever overflows on a GPU, it is retired on that computer and the reply continues in the next best one.
- **Sandbox.** What the model's commands can and cannot do, with a self-check that runs at every start (and on "Check again"): it tries, from inside the sandbox, to act as administrator, delete or read your files, write to the system, reach the network or the harness, see other programs, and run without end, and shows each result.
- **General.** Theme (dark, light or that of the system), text size, the key that sends, what opens and loads at start, where the harness keeps its files, and "Stop the harness".
- **Chats.** What new chats start with (web, memory, reply length cap), and `Soul.md`, which tells the model who it is.
- **Your data.** How much is saved, deleting all chats or adventures, and the ZIP described above.
- **Dungeon** (in Developer mode only) and **Developer.** See Developer mode.

**Sandbox.** Every command the model runs (`run_shell`) runs in bubblewrap with no network, no access to your home folder, a read-only system, no administrator rights and no way to gain them, and only its own workspace folder writable. Each command is limited to 5 seconds, 1 GB of memory (no swap), 24 processes, 4 seconds of processor time and 1 MiB per file. Each chat has a private folder in `~/.manprot-harness/workspaces` that survives restarts. The harness limits it to 256 MB and 20,000 entries. Deleting a conversation also deletes its workspace. File tools cannot leave the workspace (links included). If bubblewrap or the limits are not available, the chat does not start. Web search and page reading run in the harness itself, not in the sandbox: they only fetch public `https` pages and refuse addresses on this computer or the local network.

**Web search.** With web search on, the model searches and reads pages; it is given a short excerpt of each page around the question, because MP-02 copies long pages instead of answering from them. With it off, nothing is fetched, and if the model still reaches for the web it is asked again to answer from what it knows.

**Linux test ground.** With Developer mode on, `run_shell` can run in a small Fedora Linux instead, where the model is root and may install programs (`testground.py`). You choose its disk space (2 to 32 GB), the memory of one command and whether it has internet. Everything in it lives in one ext4 file, `~/.manprot-harness/linux/disk.img`, which cannot grow past that space, can be resized, and is deleted with one button. Setup downloads Fedora's container image (checked against its checksum) and installs Python, gcc, make and git: about 170 MB and, on a fast line, half a minute. Each command is a rootless podman container: root inside is your ordinary user outside, and it sees only that disk and, at `/work`, the files of the open chat. It gets 20 seconds (300 to install programs when the internet is on), 4 processors and 256 processes; programs left running end with the command. With the internet on, only public addresses can be reached, not this computer or the local network. The containers run without SELinux separation, because that would need your files relabeled. It needs podman, passt, e2fsprogs and fuse3; the page says what is missing. File tools keep working on the chat's folder, and the limits on that folder stay.

**Access.** The server listens on 127.0.0.1 only. The link printed at start ends in `?t=…`; opening it once unlocks that browser with a cookie (the token is in `~/.manprot-harness/webui.json`). Requests without the cookie, from another site or for another host name are refused. A page the model wrote is previewed in a sandboxed frame that cannot reach the network or the harness.

**Closing.** Ctrl+C in the terminal, or "Stop the harness" in Settings.

The page files are in `webui/`. It uses the Inter typeface under the SIL Open Font License (`webui/inter-LICENSE.txt`).

## Line mode

`launch.sh chat` is the same chat as plain lines, for scripts and pipes. It has all commands but no menus or panels. The full-screen terminal interface was removed on 2026-12-22.

```bash
./launch.sh chat
printf 'What is the capital of France?\n/exit\n' | ./launch.sh chat --no-web
./launch.sh chat --import ./example.py
./launch.sh chat --continue          # pick up the latest session
./launch.sh chat --resume            # choose a saved session
```

## Models and behavior

The default model is the local MP-02-500M-40801 export (16,384-token context). Start another compatible export with `--release DIRECTORY` or load a local Menro `inference.pt` with `--release FILE`.

MP-02-500M-40801 is a pretraining checkpoint, not a tuned chat model, so it can misread small talk as a coding task. In Chat it gets its tools only when they could help: the message is about files or commands, the workspace has files, or web access is on and the message does not ask for a piece of code. A file or command that it writes shows on the page while it is being written. If it repeats the same tool call within a turn, the harness does not run it again, and on the next repeat it stops the turn and asks for an answer without tools. A Chat request about files ends with an error instead, so that it cannot claim work it did not do. If it writes its answer inside its thinking and ends the turn, that text is shown as the reply. If it answers a question with its stock introduction ("Je suis MP-02…"), the harness asks once more without the tool instructions and says so; greetings and questions about the model keep the introduction. `/think off` usually gives it the best chance.

### Sessions

Every conversation is saved as a private file in `~/.manprot-harness/sessions` (set `MANPROT_HARNESS_HOME` to move it). Each session keeps the transcript, ratings, model context and settings. Regular files, including binary files, persist separately in `workspaces/<chat-id>`. Older text snapshots are restored the first time a chat is opened. `/sessions` lists them. `/resume N` reopens one, `/rename NAME` names the current one, and `/new`, `/clear` and `/reset` each start a new session with an empty workspace. `/connect` and `/local` also start a new session.

### Share sessions with Manprot

`/send-data` shares sessions with the Manprot team for training. Each share opens a public pull request on [Manprot/MP-Harness-Shared](https://huggingface.co/datasets/Manprot/MP-Harness-Shared), where the review policy, format and license (CC BY 4.0) are documented. `/send-data` shares the current session, `/send-data 2 5` shares listed sessions, and `/send-data all` shares every session not shared before.

Nothing is sent until you type `share`. Before that, the harness redacts keys, tokens, email addresses, home paths, IP addresses and your account and machine names, writes a preview to `~/.manprot-harness/shared/`, and shows a summary. Sessions with a connected provider are skipped, because provider terms may not allow training on their outputs. The pull request uses your `hf auth login` token. Without one, the harness asks for a token once and does not save it.

Type `/help` for commands. Thinking starts off and can be set with `/think low` or `/think medium`. In the app, a local SFT `.pt` release also shows a Thinking chip in the message box to choose Off, Low or Medium. Use `/generation live` or `/generation final` to choose when replies appear, and `/tokens 512` or `/tokens unlimited` to set or clear the generation cap. The default has no harness generation cap. Local generation still fits in the checkpoint’s context (16,384 tokens for 40,801; 4,096 for 28,321 and older).

The harness keeps one previous exchange by default. `/memory off` sends the current user turn with any tool activity from that turn, while `/memory all` retains earlier exchanges up to the model's context. When a turn no longer fits in the context, the model writes short notes about it (`compact.py`) and goes on from them with a nearly empty context; what the notes lack is still in the saved session. Workspace files persist across turns. Use `/workspace` to see files, `/export ./new-directory` to copy text files out, and `/reset` for a fresh workspace.

When you ask local MP-02 to create a single HTML page, the harness checks the saved file or saves a complete HTML reply into the workspace. It checks document structure and local asset paths, can add inline styles when the generated page references a missing stylesheet, and gives the model one retry if the first page is incomplete.

Interactive search asks DuckDuckGo first. When DuckDuckGo wants proof of a human, it is left alone for an hour and the free, keyless search services of Exa (mcp.exa.ai) and then Parallel (mcp.parallel.ai) are asked, with Wikipedia as the last resort. They get the search words and nothing else of the chat; both say that they may use what they are sent to improve their own models. Their results are marked `"via": "exa.ai"` or `"via": "parallel.ai"`, because Parallel forbids training a language model on its results and Exa's terms do not clearly allow it; Manprot Lab leaves those chats out of its training. A question for the news without a subject is answered from the feeds of BBC and France 24, TVN24 and Polsat News, or franceinfo and France 24. With web access on, searches that name Hugging Face and short names with no useful web results can query its public model catalog and publisher profiles. Fetch takes public HTTPS URLs. `/web off` disables search and fetching. Generated tasks such as `/task 40004` always use offline fixtures. The shell can compile or run code in the workspace with no network, an isolated filesystem and process namespace, no elevated privileges, and time, memory and process limits.

Connect a model with `/connect openrouter MODEL` or `/connect opencode-go MODEL`. The harness uses `OPENROUTER_API_KEY` or `OPENCODE_GO_API_KEY` (`OPENCODE_API_KEY` also works for Go), and prompts without echo if the key is absent. Switching providers starts a fresh conversation with a new workspace. A connected provider receives any workspace file contents it reads through tools. `/local` switches back to MP-02.

Models differ in how they call tools, so for a connected model the harness:

- reads calls written as text (the tags of Qwen, Mistral, LFM and MP-02, JSON in a code block) as well as native ones, and never shows them as part of the answer;
- on this computer (Lab, Unsloth Studio), asks again when a call cannot be read, moves to MP-02's text syntax when the model's chat template has no tools, and leaves out the oldest messages when the chat no longer fits;
- refuses an exact repeat of a call, except a command or a look at a file after something was changed, and asks for the answer when the model keeps repeating, ends without one or runs out of steps.

- [OpenRouter model catalog](https://openrouter.ai/models)
- [OpenCode Go connection and session settings](https://opencode.ai/docs/console/harnesses/)

## A local stand-in model for MP-02 data (Unsloth Studio)

`/connect unsloth MODEL` uses a model served by Unsloth Studio on this computer, at `http://127.0.0.1:8888/v1` (set `UNSLOTH_URL` for another address). It works in Chat, Agent and Dungeon and in every interface. Set `UNSLOTH_API_KEY` in the environment. It is never printed or saved. The model must be loaded in Studio; otherwise the error repeats Studio's own message. MP-02's weights are not loaded for it: the desktop and web app load the local model at start as before (use `--device cpu` there to keep the GPU free), but the line mode and the driver below never do.

This provider answers in MP-02's place, to make MP-02 training data:

- It gets MP-02's system prompt (`You are MP-02, made by Manprot.`, the instructions, the date, the web-off line) without the section on the model's own files, which its training rows can't show. In their place it is told what those files say about MP-02: a small model on the user's computer that speaks English, Polish and French and is friendly, direct and brief. The text tool syntax is replaced by the native function list. Other providers still get a shortened prompt.
- Web pages are cut to the excerpt local MP-02 gets (1,600 characters), so the answers rest on what MP-02 will see.
- `/think off` sends `enable_thinking: false`. `low` and `medium` send `enable_thinking: true` with `reasoning_effort`. Studio returns the reasoning as `reasoning_content`, and it is saved on each assistant message with its effort. A reply cap gets 2,048 extra tokens for thinking.
- Requests carry `enable_tools: false`, so Studio's own web search and code tools stay out and only the harness tools are offered.
- With web access off, the system prompt says so (`Web access is off in this chat. Answer from what you know, …`), for every provider including local MP-02, and connected providers are not offered `web_search` or `web_fetch`. With web on the prompt is unchanged.
- As with every connected provider, the harness's aids for MP-02 (making the calculator call itself, opening knowledge-base passages, the second try after an introduction) are skipped. The model calls tools itself. A session made with it can be resumed only while the same provider and model are connected.

### Driving conversations from the Linux shell

`launch.sh drive` (`drive.py`) runs one turn per shell call, for an agent that writes the user side. The sessions are kept in `~/.manprot-harness-drive` (`--home` or `MANPROT_DRIVE_HOME` changes it), never in `~/.manprot-harness`. Each turn goes through the real chat path (`Chat.turn` → `interactive_turn`) with the `unsloth` provider, memory `all`, and the sandboxed tools.

```bash
./launch.sh drive new --mode chat --web on --think off --tag web     # prints an id
./launch.sh drive say 3c2f37aa "What changed in the latest Rust release?" [--think low]
./launch.sh drive show 3c2f37aa
./launch.sh drive list [--tag web]
./launch.sh drive rate 3c2f37aa 2 dislike          # like | dislike | clear
```

`say` prints the reply, one line for each tool call with its result, and whether the model thought. A failed turn saves nothing, prints one `error:` line and exits with status 1. Ratings are the harness's own (`feedback`).

### Exporting SFT rows

```bash
./launch.sh drive export --out ./gemma-sft.jsonl            # every tag except "test"
./launch.sh drive export --tag web --out ./web.jsonl
./launch.sh pack --src ./gemma-sft.jsonl --out ./gemma-pack
```

Rows have the shape `collect` writes (`id`, `source`, `slice` (the tag), `messages` through `train_messages`, `provenance`) plus `variant`. Each conversation yields a `think` row, with the reasoning and its effort, and a `nothink` row, with the reasoning removed and effort `off`. A conversation without any reasoning yields only the `nothink` row. Both rows share one `id`, so `pack_sft.py` puts them on the same side of the split; in validation it keeps only the first (`think`).

The system message is the text the stand-in was sent, with MP-02's text tool syntax in place of the function list (`providers.stand_in_system`). Rows of web-off chats carry the web-off line, also when they were recorded before it existed. Conversations are cut before the first turn that:

- was disliked,
- has no final answer, or was cut at the token cap,
- contradicts MP-02's identity, in the reply or the thinking: "I am Gemma", "trained by Google", "As Claude, …", "I'm not MP-02", or a model name (Gemma, Claude, ChatGPT, OpenAI, …) the user or a tool did not bring up first,
- called the web while web access was off,
- opened the model's own files (`knowledge-base/`, `skills/`, `utilities/`, `Soul.md`, `Manprot.md`) when the user had not asked about them,
- would make the conversation longer than one 4,096-token pack row.

A later turn depends on the earlier ones and can't be trained without them, so the cut drops it too. Tool calls the harness refused as exact repeats are removed together with their refusal. Other tool errors stay. The export prints every cut and a JSON summary.

`scripts/pack_sft.py` (through `menro.chat.encode_conversation`) supervises only assistant turns. For each assistant step it trains `<think>EFFORT\n…</think>`, or the empty `<think>\n\n</think>` when thinking is off, then the text, each `<|tool_call|>{…}<|/tool_call|>`, and `<|im_end|>`. System, user and tool messages and the `<|im_start|>assistant` header are masked.

## Collect training data

Start with executed reference solutions for six task families, including C and Python repairs, HTML, and offline document retrieval.

```bash
./launch.sh collect --provider reference --count 100 --out ./tool-reference.jsonl
```

For teacher-generated examples, choose an OpenRouter model with tool support and text distillation enabled. The harness requests distillable routing and saves only episodes with full verification credit. Supply `OPENROUTER_API_KEY` through the environment or the hidden prompt. `--count`, `--max-turns`, and `--max-tokens` bound the workload. Requests use the connected account's balance.

```bash
./launch.sh collect --provider openrouter \
  --model YOUR_MODEL_ID --start-seed 41000 --count 20 --out ./tool-teacher.jsonl
```

Each row contains assistant tool calls, actual tool observations, the final answer, and provenance. Seed ranges below 100000 are for training. The default begins at 40000, giving these examples their own range away from the earlier seed-20000 reference set. The same task ID keeps repeat traces on the same side of the training/validation split. HTML verification checks structure. C and Python verification runs code in the workspace.

OpenCode Go is available in interactive coding mode. Its terms restrict automated output collection and using outputs to develop competing models. Use the reference generator or OpenRouter’s distillation route for this training dataset. [OpenCode terms](https://opencode.ai/legal/terms-of-service) · [OpenRouter distillation](https://openrouter.ai/docs/cookbook/evaluate-and-optimize/distillation)

## Pack a local dataset

Repeat `--src` to include additional compatible SFT files.

```bash
./launch.sh pack --src ./tool-reference.jsonl --out ./tool-pack
```

## Code

| Files | |
|---|---|
| `harness.py`, `console.py` | command line, line mode |
| `desktop.py`, `window_frame.py`, `desktop_worker.py` | desktop window, its frame, and the model's process |
| `webui.py`, `assets.py` | web server for the browser, files it serves |
| `app.py`, `transcript.py`, `catalog.py` | state behind the page: actions and worker, messages on screen, list of chats |
| `webui/` | the page: `index.html`, `app.css` and the modules in `js/` |
| `chat_core.py`, `commands.py`, `prompts.py`, `sessions.py` | one chat, its slash commands, what the model is told, saving |
| `engine.py`, `agent.py`, `html_pages.py`, `calculator.py`, `web_tools.py` | one turn, Agent mode, and the tools |
| `sandbox.py`, `sandbox_check.py`, `library.py` | workspace and limits, self-check, the model's own files |
| `testground.py` | the model's own Fedora Linux |
| `story.py`, `world.py` | adventures and their moves, and what the persistent world notes |
| `drafting.py` | a tool call shown while it is written |
| `compact.py` | compacting: when, what the model is asked, what is kept |
| `providers.py`, `tool_json.py`, `fastgen.py`, `model_store.py` | running models, repairing tool calls, fast generation, downloads |
| `training.py`, `dataset.py`, `share.py` | collect, verify and pack; the ZIP; `/send-data` |
| `drive.py` | turn-by-turn chats with an Unsloth Studio model from the shell, and their SFT export |

## Local checks

Run these from the repository root on Linux after `uv sync --locked`. Set `MANPROT_TEST_MODEL` to a downloaded MP-02 40801 folder for the desktop tests. The tests use disposable profiles. The desktop tests need a virtual display; `desktop_smoke.py` loads the real checkpoint on the CPU, and `desktop_process.py` launches the app twice to check forced and graceful shutdown. `agent_tasks.py` needs the real model and takes several minutes on a GPU. Never adjust the harness to its held-out tasks.

```bash
.venv/bin/python -B -W error::RuntimeWarning tests/test_harness.py
.venv/bin/python -B tests/test_agent.py
.venv/bin/python -B tests/test_library.py
.venv/bin/python -B tests/test_drive.py
.venv/bin/python -B tests/test_connected.py
.venv/bin/python -B tests/test_compact.py
.venv/bin/python -B tests/test_portable.py
.venv/bin/python -B tests/test_story.py
.venv/bin/python -B tests/test_linux.py
.venv/bin/python -B tests/linux_ground.py                         # sets up a real one (170 MB)
node --test tests/page.test.mjs
QT_QPA_PLATFORM=xcb QTWEBENGINE_CHROMIUM_FLAGS=--disable-gpu xvfb-run -a -s '-screen 0 1600x1000x24' .venv/bin/python -B tests/desktop_smoke.py
QT_QPA_PLATFORM=xcb QTWEBENGINE_CHROMIUM_FLAGS=--disable-gpu xvfb-run -a -s '-screen 0 1600x1000x24' .venv/bin/python -B tests/desktop_context.py
QT_QPA_PLATFORM=xcb QTWEBENGINE_CHROMIUM_FLAGS=--disable-gpu xvfb-run -a -s '-screen 0 1600x1000x24' .venv/bin/python -B tests/desktop_story.py /tmp/shots    # settings, adventures, live files
xvfb-run -a -s '-screen 0 1600x1000x24' .venv/bin/python -B tests/desktop_process.py
.venv/bin/python -B tests/agent_tasks.py --samples 5              # and --held-out
```

## License

The code in this repository is under the [MIT license](LICENSE). The Inter typeface in `webui/` is under the SIL Open Font License. The portable packages also contain Python, Qt for Python (PySide6, LGPL), PyTorch and other libraries; each keeps its own license, found in the `.dist-info` folders of `runtime/`. The models on Hugging Face have their own licenses.
