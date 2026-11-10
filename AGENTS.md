# ears-metal

Native C++20 + Metal 4.1 LAION Humaneness Ears Medium (`ears`): voice quality, emotion, vocal bursts and speaker
vectors per clip. Read `README.md` first; engineering log and measurements: `HANDOFF.md`.

- Build: `make` (Xcode 27, macOS 27+). Parity before any change lands, on the 24-clip set in `~/works/artifacts/ears-metal/parity-20261107/`:
  `tools/compare_json.py` must keep 24/24 identical regions and event spans, all top-1 classes, standardized-score
  error <= 0.0036 and speaker cosine >= 0.9999998; `build/ears taps TAPS` per stage.
- Benchmarks under `fornace-gpu-lock run`; `build/ears profile TAPS` for encode, heads and per-kernel GPU time.
- Exact-only: changes that lower parity stay opt-in behind an environment variable (owner, 2026-11-07).
- `host/` is a squashed git subtree of `Fornace/metal-audio-host`: change those files there, then
  `git subtree pull --prefix=host matchbox::github/Fornace/metal-audio-host main --squash` and run the parity check.

## Homes

| What | Where |
|---|---|
| Code | `~/works/repos/ears-metal`, `matchbox::github/Fornace/ears-metal` |
| Shared host files | `host/`, subtree of `~/works/repos/metal-audio-host` (`matchbox::github/Fornace/metal-audio-host`) |
| Release (binary, metallib, weights, metadata, licences, release.json) | R2 `fornace-models/ears-20261107/`, public `https://pub-06296f388be24ad49bd4b3555598523b.r2.dev/ears-20261107/` |
| Local install | `~/Models/ears-current` via `~/works/repos/fornace-models/install.sh ears` |
| Release staging copy | `~/works/artifacts/fornace-audio-releases/ears-20261107` |
| Upstream | `laion/humaneness-ears-base-medium` @ 81850697 (`medium/`), CC BY 4.0 |
| Dev models folder | `models/` (git-ignored): `model.safetensors` + `ears-meta.safetensors` |
| Team skill | `fornace-speech` (`soffio://skills/team/fornace/fornace-speech`), covering the four family tools |
| Family | `~/works/repos/melband-metal`, `~/works/repos/reuse-metal`, `Fornace/orukeet-metal` |
