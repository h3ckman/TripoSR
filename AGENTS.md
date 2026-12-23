# Agent guide: h3ckman/TripoSR

Alex's fork of [VAST-AI-Research/TripoSR](https://github.com/VAST-AI-Research/TripoSR) (MIT), kept as the pinned source of TripoSR for Thingforge's photo to 3D. Thingforge is an iPhone and iPad app for 3D printing; its plan and decisions live in [h3ckman/forge](https://github.com/h3ckman/forge). This file is the start for every agent, and for people too; `CLAUDE.md` only points here.

## What the fork is for
- **A clean, pinned copy of upstream.** `h3ckman/forge-private`, Thingforge's private repo for code and data (named `forge-models` until 2026-12-22), pins this fork at a commit and does everything else in its `models/` folder: the cut at the triplane, the Core ML export, golden outputs, benchmarks and releases. Name `forge-private` freely; never quote it here, since this fork is public.
- **What of ours goes in:** this guide, and small fixes the pipeline needs, each on its own branch with a PR into this fork's `main`. Pipeline code, notebooks, outputs and weights stay in `forge-private` or on disk.
- **Upstream is dormant:** its last code change merged on 2024-05-14 (d26e331); 107cefd (2026-06-04) only edits README badges. Take an upstream change only through a PR into this fork, after reading its diff. Nothing goes from here to upstream.

## TripoSR's shape
One photo in, a mesh with vertex colors out. The classes are wired by `config.yaml` in the Hugging Face repo [`stabilityai/TripoSR`](https://huggingface.co/stabilityai/TripoSR); `tsr/system.py` (`TSR`) runs them in order.

| Stage | What it is | Code |
|---|---|---|
| Image encoder | DINO ViT-B/16 (`facebook/dino-vitb16`), 512×512 input, 12 layers, 768 channels | `tsr/models/tokenizers/image.py` |
| Transformer | 16 layers, 1024 channels, cross-attention to the image tokens; no camera input | `tsr/models/tokenizers/triplane.py`, `tsr/models/transformer/` |
| Triplane | 3 planes of 32×32 tokens, upsampled to 64×64 with 40 channels, about 1 MB. **The seam:** the app hands this to Sampo3D | `TriplaneUpsampleNetwork` in `tsr/models/network_utils.py` |
| Decoder | A NeRF MLP (width 64, SiLU, 9 hidden layers, about 0.1 MB) that answers "how solid is it here?" for any point | `NeRFMLP` in `tsr/models/network_utils.py`, `tsr/models/nerf_renderer.py` |
| Marching cubes | Density on a 256³ grid, threshold 25, vertices scaled into a unit box | `extract_mesh` in `tsr/system.py`, `tsr/models/isosurface.py` |

The stages in plain words, and the triplane explained: forge [`docs/design-pipeline.md`](https://github.com/h3ckman/forge/blob/main/docs/design-pipeline.md). The figures and their sources: forge [`docs/research/photo-to-3d.md`](https://github.com/h3ckman/forge/blob/main/docs/research/photo-to-3d.md), section 1.

## Licenses
- **Code:** MIT (`LICENSE`). **TripoSR's weights:** MIT, not gated. **DINO's weights:** Apache-2.0; they ride inside TripoSR's `model.ckpt`.
- Anything built from the weights carries both notices: TripoSR's MIT and DINO's Apache-2.0.
- Check anything new (a dependency, a snippet, a model) against forge [D-23](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-23-license-boundaries.md) before using it.
- Background removal is Apple Vision on the device, or BiRefNet_lite (MIT) for the Rust route; both run outside this repo. RMBG-1.4, RMBG-2.0 and rembg's default model are non-commercial and never used.

## Traps in upstream's code
- **rembg's default model.** `run.py` calls `rembg.new_session()` with no model name unless you pass `--no-remove-bg`, and `gradio_app.py` does so at start-up. rembg's default is `bria-rmbg`, which is RMBG-2.0. So: always pass `--no-remove-bg`, never run `gradio_app.py`, and never call `remove_background` with a default session.
- **`--no-remove-bg` takes the image as it is** (`convert("RGB")`): the object already cropped to 85% of the frame on 0.5 gray. An RGBA cut-out loses its alpha there, so composite it first, as `run.py` does without the flag (`resize_foreground`, then the gray blend).
- **Marching cubes:** `torchmcubes` installs from git, unpinned, and is written for CUDA. `isosurface.py` retries on its CPU build when the CUDA kernel is missing, if the extension built at all; whether it builds on Apple silicon is unconfirmed. Forks named in forge's research add CPU fallbacks: PyMCubes ([upstream PR 153](https://github.com/VAST-AI-Research/TripoSR/pull/153), [laffitupallday-sketch](https://github.com/laffitupallday-sketch/TripoSR)), scikit-image ([mren2304](https://github.com/mren2304/TripoSR)), and Apple MPS with CPU marching cubes ([upstream PR 155](https://github.com/VAST-AI-Research/TripoSR/pull/155)). A fallback we need comes in as a small fix, by PR into this fork.
- **No MPS in `run.py`:** it switches to `cpu` whenever CUDA is missing, so `--device mps` is ignored on a Mac. Running on MPS needs a small fix (PR 155 shows one).
- **Loose dependencies:** `torch` isn't in `requirements.txt`, and `rembg`, `huggingface-hub`, `gradio` and `torchmcubes` aren't pinned. Record the exact versions you ran in the step's issue.
- **Downloads:** the first run fetches `config.yaml` and `model.ckpt` (1,677,246,742 bytes) from `stabilityai/TripoSR` into Hugging Face's cache (`~/.cache/huggingface`), unless `--pretrained-model-name-or-path` names a local folder. DINO's `config.json` is fetched from `facebook/dino-vitb16` too, even with a local folder (`tsr/models/tokenizers/image.py`). The weights aren't gated, so no token is needed.

## The rules
- **Nothing secret in git:** no tokens (an `HF_TOKEN` included), keys or personal network details.
- **No weights, models or large data in git:** weights stay in Hugging Face's cache or a local folder outside the repo; outputs go to `$TMPDIR`. Converted models are built and released from `forge-private` with SHA-256 checksums.
- **Upstream's files stay as they are,** except for a small fix on its own branch and PR. Each new source file starts with an SPDX line: `# SPDX-License-Identifier: MIT`.
- **No Claude attribution** in commits, PRs or comments.
- **American English** in everything we write.

## How work runs
- **One session per repo, one worktree per session.** The main checkout, `~/Development/TripoSR`, stays on `main`, clean. Make a worktree with the sandbox off: `git -C ~/Development/TripoSR worktree add ~/Development/TripoSR/.claude/worktrees/<name> -b <type>/<name> origin/main`. Name the folder in every command (`git -C <path>`) instead of `cd`.
- **Worktrees stay out of git through `.git/info/exclude`** (`.claude/worktrees/`), since upstream's `.gitignore` doesn't list `.claude/`. On a fresh clone, add that line there rather than to `.gitignore`.
- **Branches** are named `docs/…`, `fix/…` or `chore/…`. Push explicitly: `git -C <worktree> push origin HEAD:refs/heads/<branch>`.
- **PRs go to this fork:** `gh pr create --repo h3ckman/TripoSR --base main …`. In a fork, `gh` without `--repo` can offer upstream as the base, so name the repo every time. Squash merges, titled with the PR title, after the director or the effort's manager reviews.
- **Commits:** stage files by path, never `git add -A`; a plain-English subject; a `Refs` trailer naming the issue, `Refs h3ckman/forge#336` or the step's own (for example `Refs h3ckman/forge-ios#408`).
- **Tracking:** this fork has no issues of its own. Work is tracked on the step's issue with forge's `~/Development/forge/tools/github/track.py`; what a session learned goes in that issue's closing comment.
- **Not a kit repo:** no `scripts/check.sh`, hooks or `.claude/rules` here. The family's session rules still apply: forge [`tools/claude/rules/`](https://github.com/h3ckman/forge/tree/main/tools/claude/rules).

## Commands
**The environment below is a starting point, for the conversion step to confirm** ([h3ckman/forge-ios#408](https://github.com/h3ckman/forge-ios/issues/408)); it hasn't been run yet. Python 3.11 is a guess that fits upstream's old pins (`transformers==4.35.0`, `Pillow==10.1.0`). `.venv/` is already git-ignored.

```bash
uv venv --python 3.11 <worktree>/.venv
uv pip install --python <worktree>/.venv/bin/python torch
uv pip install --python <worktree>/.venv/bin/python -r <worktree>/requirements.txt
<worktree>/.venv/bin/python <worktree>/run.py <prepared image> --no-remove-bg --mc-resolution 256 --output-dir $TMPDIR/triposr
```

- The install reaches PyPI, GitHub (`torchmcubes`) and Hugging Face. `torchmcubes` compiles against the installed `torch`, so `torch` goes in first.
- **Not built yet:** a run on MPS (needs the `run.py` fix above), a CPU marching-cubes fallback if `torchmcubes` won't build, and everything past the reference run (the cut, Core ML, ONNX, comparisons, benchmarks), which lives in `forge-private`.

## Hardware references
Check a GPU feature here before relying on it in anything built from this model:
- [vulkan.gpuinfo.org](https://vulkan.gpuinfo.org), the public Vulkan device database, for Android and desktop GPUs;
- Apple's [Metal feature set tables](https://developer.apple.com/metal/capabilities/);
- wgpu's [`Features`](https://docs.rs/wgpu/latest/wgpu/struct.Features.html) and [`Limits`](https://docs.rs/wgpu/latest/wgpu/struct.Limits.html);
- forge [`docs/platforms.md`](https://github.com/h3ckman/forge/blob/main/docs/platforms.md), *Hardware references*, once that section lands.

## Where the plan lives
- **The tracking issue:** [h3ckman/forge#336](https://github.com/h3ckman/forge/issues/336).
- **The plan:** forge [`docs/plans/photo-to-3d.md`](https://github.com/h3ckman/forge/blob/main/docs/plans/photo-to-3d.md), once it lands. The research: forge [`docs/research/photo-to-3d.md`](https://github.com/h3ckman/forge/blob/main/docs/research/photo-to-3d.md).
- **The steps:**
  - the conversion pipeline, which pins this fork: [h3ckman/forge-ios#408](https://github.com/h3ckman/forge-ios/issues/408);
  - Sampo3D's decoder and meshing: [h3ckman/sampo-3d#72](https://github.com/h3ckman/sampo-3d/issues/72);
  - the Rust spike: [h3ckman/sampo-3d#73](https://github.com/h3ckman/sampo-3d/issues/73);
  - the trial on devices: [h3ckman/forge-ios#409](https://github.com/h3ckman/forge-ios/issues/409);
  - TripoSG: [h3ckman/forge-ios#410](https://github.com/h3ckman/forge-ios/issues/410);
  - the app feature: [h3ckman/forge-ios#411](https://github.com/h3ckman/forge-ios/issues/411).
- **Decisions:** [D-09](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-09-model-creation.md) (model creation), [D-23](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-23-license-boundaries.md) (licenses), [D-51](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-51-ai-providers-shared-instructions.md) (AI in Thingforge, including how models reach the device).

## Who to ask
- **Your parent session first:** the session that briefed you, named in your brief (today, Manager · AI models, which works for Alex directly).
- **Alex** for anything on forge's *Ask Alex first* list ([`docs/guides/working-with-claude.md`](https://github.com/h3ckman/forge/blob/main/docs/guides/working-with-claude.md)), and always before contacting upstream (issues, PRs, comments), creating a repo, spending on a paid API, or publishing weights or models.
