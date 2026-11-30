# Two-model red-team audit log

Goal: run a cross-adversarial improvement loop on this checkout using only
`opencode/hy4-flash-free` (hy4, variants none/high) and `opencode/big-pickle`
(big-pickle). Every finding needs a reproducible command with expected vs
actual. The finder never verifies its own fix; the other model reruns the same
repro. Every round starts and ends with `ci_parity.py --stage pre-push`.

## Setup observations

- Model mapping verified with `tools.opencode.models`: both IDs active, cost
  0/0. hy4 variants: none, high. big-pickle: no variants.
- `pstack-models.md` names `opencode/beam-free` for swarm workers. Excluded:
  the operator forbids every model except the two above.
- `ci_parity.py` sets `COVERAGE_FAIL_UNDER = 70`. The 55 in the root AGENTS.md
  is not the gate. `ci_parity.py` is the source of truth.
- Plain `python scripts/maintenance/ci_parity.py --stage pre-push` on a clean
  `main` printed "No src/tests/scripts/requirements changes in this push;
  skipping gating checks" and exited 0 without running a gate. Real baselines
  therefore use `--force-all`.

## Isolation experiment

| Option | Command run | Observed |
| --- | --- | --- |
| worktree | `tools.opencode.worktree_create({name: "redteam-2model"})` | New directory `.../worktree/e7eb73/redteam-2model` with its own index and working tree. `git branch --show-current` was empty: the tool leaves HEAD **detached** at `e8c0f23`. `git switch -c redteam-2model` created the commit branch. `main` working tree stayed at `e8c0f23` with its untracked `reports/` files untouched. |
| branch only | `git branch redteam-branch-only HEAD` (no checkout) | Ref created, no directory, shares the caller's working tree. `git branch --list "redteam-*"` shows only this ref until the worktree branch is created. Any edit or gate run on a branch-only setup acts on the `main` checkout and its ~120 untracked report files. |

Recommendation (observed, not preference): use a worktree plus an explicit
`git switch -c`. The tool alone does not give a named branch, and a plain
branch gives no filesystem isolation from `main`.


## Baseline

| Stage | Command | Result |
| --- | --- | --- |
| R0 start, plain | `python scripts/maintenance/ci_parity.py --stage pre-push` | exit 0, gates skipped (no gate-scope diff vs upstream) |
| R0 start, forced | `python scripts/maintenance/ci_parity.py --stage pre-push --force-all` | exit 1. PASS: ruff-check 0.4s, ruff-format 0.4s, mypy 25.6s, docs-drift 0.9s, bandit 7.6s, import-sweep 20.3s, integration 39.3s (214 passed, 1 skipped, 2 xfailed). FAIL: pip-audit 214.8s (network `Connection interrupted` + `ResolutionImpossible` on `requirements/base.txt:28`); unit+coverage 291.1s (`tests/unit/test_preload_warmup.py` hit the 120s pytest timeout while downloading ms-marco-MultiBERT-L-12.zip, 98.7 MB). |

Baseline is RED before any change. Both failures are environmental: pip-audit
cannot resolve/download in this sandbox, and the worktree has no flashrank
model cache (`main/.model_cache` has `ms-marco-MultiBERT-L-12` and
`rank-T5-flan`; the fresh worktree has neither). Gate comparisons below are
per-step: a round is rejected only if it breaks a step that was PASS at this
baseline.

## Round protocol state

Attacker alternation R1 hy4, R2 big-pickle, R3 hy4, ...
The finding model never verifies its own fix. The other model reruns the
exact repro and the regression gates before the finding is closed.

## Model experiment (proto)

Same brief given to three configurations: one reproducible defect, read-only,
in `coord_cache.py` / `SessionManager` / `build_state.py` / `routes_chat.py` /
`sse_helpers.py`.

| Config | Session | Reproducible findings | Observation |
| --- | --- | --- | --- |
| big-pickle | ses_dd35098b3ffeTPRSqPHn64tyv6 | PROTO-P-1, coord batch TTL | Ran a self-asserting `python -c`; failed with `AssertionError` and printed expected/actual. |
| hy4 none | ses_dd35098a3ffeq5anLuW5bbtFnx | PROTO-H-NONE-1, same coord batch TTL | Repro used `save_coords_sync` + an `UPDATE created_at` to 8 days ago; printed `get_coords: None` vs `get_coords_batch: {1: [{'x': 1}]}`. Shortest command, explicit expected/actual, but no assert. It created temp dirs under worktree `.model_cache` and reports removing them. |
| hy4 high | ses_dd35098afffe83yABy4Qdp3y3O | PROTO-H-HIGH-1, same coord batch TTL | Ran `python -c` printing single/batch/sync side by side; clear contrast but no assert, so exit code stayed 0. |

All three converged on the same defect: count 1/1/1. No model found an extra
finding. Quality difference observed: big-pickle's repro is self-asserting and
exits 1 on the defect; hy4 none gives the shortest command with explicit
expected/actual; hy4 high gives a three-way single/batch/sync contrast but no
assert. Order recommendation (observed, not preference): big-pickle first,
because its self-asserting repro gives the loop a hard pass/fail signal. This
is a tie-break on evidence quality, not on finding count. Variant recommendation:
none and high are indistinguishable on this sample; use none by default and
reserve high for a contested finding. Sample size is one defect, so both
recommendations are weak evidence. See the final report.

## R1 - attacker hy4

### RT-R1-001 - expired coords leak through the batch read path

- Source: `src/cache/coord_cache.py:516-540`, especially the SELECT at line 524.
  Single read checks `_coords_expired` at line 581 and sync read at line 620.
  Batch read selects only `coords`, never `created_at`, and returns rows
  directly at line 532.
- Repro command (run from checkout root, temp DB only):

  ```powershell
  python -c "import sys,time,asyncio,sqlite3,tempfile,pathlib,importlib; sys.path.insert(0,'src'); m=importlib.import_module('cache.coord_cache'); d=pathlib.Path(tempfile.mkdtemp(prefix='proto_p1_')); m.COORD_CACHE_DIR=d/'cc'; m.COORD_CACHE_DB=d/'cc'/'coords.db'; cc=m.CoordCacheManager(); cc._create_schema_sync(); fh='proto-p1'; c=sqlite3.connect(m.COORD_CACHE_DB); c.execute('INSERT OR REPLACE INTO coords (file_hash,page_num,coords,created_at) VALUES (?,?,?,?)',(fh,7,b'[1]',time.time()-(m.CACHE_TTL_DAYS+1)*86400)); c.commit(); c.close(); single=asyncio.run(cc.get_coords(fh,7)); batch=asyncio.run(cc.get_coords_batch(fh,[7])); asyncio.run(cc.close()); print('get_coords ->',single); print('get_coords_batch ->',batch); assert batch=={}, 'TTL expired row leaked through batch: '+repr(batch))"
  ```

- Expected: `get_coords -> None`, `get_coords_batch -> {}`.
- Actual (measured, hy4 rerun of the big-pickle repro):
  `get_coords -> None`, `get_coords_batch -> {7: [1]}`, `AssertionError`,
  exit 1.
- Second independent repro (hy4-high variant) measured:
  `single= None`, `batch = {1: [[1.0, 2.0, 3.0, 4.0, 'stale']]}`,
  `sync  = None`.
- Impact: `document_hydrator` uses the batch path, so expired 7-day-old word
  coordinates are served for PDF highlighting.
- Repro note: the command string first handed to the defender had one extra
  closing parenthesis at the end and produced `SyntaxError: unmatched ')'`.
  Removing that single character gives the working repro above. The corrected
  command, not the malformed one, is the canonical repro.

### R1 defense - big-pickle

- Defender session: ses_dd34b36c5ffe28XoLZwXPH9Ra1.
- Before fix (corrected repro): `get_coords -> None`,
  `get_coords_batch -> {7: [1]}`, `AssertionError`, exit 1.
- Regression test added first: `tests/unit/cache/test_coord_cache_batch_ttl.py`;
  on unfixed code `1 failed` at
  `assert 7 not in {7: [{'x': 7}], 8: [{'x': 8}]}`.
- Fix: `_get_coords_batch_impl` now selects `page_num, coords, created_at`,
  skips rows where `_coords_expired(row[2])` is true, and keeps the existing
  log / `_conn_healthy = False` / re-raise behavior. Public API unchanged.
- Commit: `d89ceadd00ee094aeb43e74aee78423df4ca6b7e`
  `fix(cache): apply TTL to batch coord reads (RT-R1-001)`
  (2 files: `src/cache/coord_cache.py`, `tests/unit/cache/test_coord_cache_batch_ttl.py`).
  `docs/redteam/` left untracked. No ci_parity run by the defender.

### R1 verification - hy4 (opposite model, required by protocol)

- Same corrected repro rerun at HEAD d89cead:
  `get_coords -> None`, `get_coords_batch -> {}`, exit 0. Defect gone.
- Targeted tests rerun by hy4:
  `pytest tests/unit/cache/test_coord_cache_batch_ttl.py
  tests/unit/cache/test_coord_cache_read_failure.py
  tests/unit/test_coord_cache_cross_loop.py
  tests/unit/test_coord_cache_invalidation_repro.py -q`
  -> `12 passed in 4.99s`, exit 0.
- Diff check: commit touches exactly the two intended files.
- R1 gate regression and recovery: first round-end forced gate reported
  `docs-drift FAIL` (new test file made readme's `446 unit test files` stale).
  Per protocol rule 3 the offending commit d89cead was rolled back with
  `git reset --soft HEAD~1`, readme was resynced with
  `python scripts/maintenance/update_readme.py`, and the same fix was
  recommitted as `1f79ef7 fix(cache): apply TTL to batch coord reads (RT-R1-001)`
  with 3 files. `update_readme.py --check` then exited 0. pip-audit PASS on
  this run (145.2s), so the baseline pip-audit failure was transient network.
- Opposite-model recheck (big-pickle, ses_dd3310a2dffeqLxB9N3F2upemr):
  same repro -> `get_coords -> None`, `get_coords_batch -> {}`, exit 0.
  `git show --stat 1f79ef7` shows only readme count 446->447, coord fix, and
  the new test. Verdict: **fixed**.
- Status: fixed.

## R2 - attacker big-pickle

### RT-R2-001 - stale finalize clobbers an already terminal build

- Attacker session: ses_dd3455d2dffetWPIVVDKMpbfj1.
- Source: `src/core/session/manager.py:918-941` `finalize_build_state`.
  Unlike `update_build_state`/`apply_event`, it stored any passed snapshot
  unconditionally.
- Repro (temp script from the attacker, rerun by hy4 before the fix):

  ```powershell
  @'
  from core.session import SessionManager
  from core.build_state import complete_build, cancel_build
  sid = "rt-r2-stale-finalize"
  SessionManager.reset()
  SessionManager.init_build_state("doc.pdf", "hash", session_id=sid)
  stale = SessionManager.get_build_state(session_id=sid)
  SessionManager.finalize_build_state(
      complete_build(SessionManager.get_build_state(session_id=sid), cache_used=False),
      session_id=sid,
  )
  SessionManager.finalize_build_state(cancel_build(stale), session_id=sid)
  build = SessionManager.get_build_state(session_id=sid)
  expected = ("done", False)
  actual = (build.phase.value, SessionManager.get("rebuild_cancelled", session_id=sid))
  print(f"expected={expected} actual={actual}")
  assert actual == expected, f"stale finalize clobbered terminal build: expected {expected}, actual {actual}"
  '@ | Set-Content -Encoding UTF8 $env:TEMP\rt_r2_stale_finalize.py; $env:PYTHONPATH='src'; python $env:TEMP\rt_r2_stale_finalize.py
  ```

- Expected: `('done', False)`. Actual (hy4 rerun, pre-fix): `('cancelled', True)`
  with `AssertionError`, exit 1.
- Impact: a late cancellation built from a pre-completion snapshot can flip a
  successful build to CANCELLED in `build_state` and `rebuild_cancelled`.
- Regression test added to the existing `tests/unit/test_build_state.py` (not a
  new file, so readme test-count drift is avoided). Pre-fix result:
  `1 failed, 5 passed`, `assert <BuildPhase.CANCELLED> == <BuildPhase.DONE>`.
- Fix refinement: the first guard ignored every terminal stored build and broke
  the legitimate path where `init_build_state`'s live object is mutated then
  finalized. Final guard requires `current is not build`, so only a distinct
  (stale snapshot) object is rejected. `copy.copy(current)` is returned to keep
  SSoT isolation.
- After fix: repro `expected=('done', False) actual=('done', False)`, exit 0;
  `pytest tests/unit/test_build_state.py tests/integration/test_chat_expander_verify_b.py -q`
  -> `9 passed`; `ruff check`, `ruff format --check`, `mypy src` all pass.
- Commit: `7f8f986 fix(core): ignore stale terminal build finalize (RT-R2-001)`
  (2 files: `src/core/session/manager.py`, `tests/unit/test_build_state.py`).
- A forced gate launched during the in-progress fix is discarded as
  contaminated: it read the new test before the fix and also hit an unrelated
  timing flake (`test_to_thread_keeps_loop_responsive`, 3 heartbeats vs 4).
  A clean gate is run after the opposite-model recheck.
- Opposite-model recheck (big-pickle, ses_dd3310a2dffeqLxB9N3F2upemr): repro
  `expected=('done', False) actual=('done', False)`, exit 0; targeted pytest
  `9 passed in 12.82s`; `git show --stat 7f8f986` touches only manager.py and
  test_build_state.py. Verdict: **fixed**.
- Status: fixed, pending clean round-end gate.

## R3 - attacker hy4 (high variant)

### RT-R3-001 - MemoryCache hit rate is never refreshed

- Attacker session: ses_dd32fe7abffeEy9vnHw3xlTI3V.
- Source: `src/services/optimization/backends.py:279-290`. `DiskCache.get_stats()`
  (524-528) and `SemanticCache.get_stats()` (788-793) call
  `update_hit_rate()`; `MemoryCache.get_stats()` returns the stale `self.stats`.
  Attacker also flags `ObjectCache.get_stats()` (628-634) as the same defect.
- Repro (hy4 confirmed, self-asserting):

  ```powershell
  python -c "import sys,asyncio; sys.path.insert(0,'src'); from services.optimization.backends import MemoryCache; c=MemoryCache(); asyncio.run(c.set('k','v')); asyncio.run(c.get('k')); [asyncio.run(c.get('miss'+str(i))) for i in range(3)]; s=c.get_stats(); exp=s.total_hits/s.total_requests; print('reported',s.hit_rate,'expected',exp); assert s.hit_rate==exp,(s.hit_rate,exp)"
  ```

- Expected: `reported 0.25` (1 hit / 4 requests). Actual: `reported 1.0`,
  `AssertionError: (1.0, 0.25)`, exit 1.
- Impact: `CacheManager.get_stats()["memory"]` keeps showing a 100% hit rate
  after misses accumulate, so cache effectiveness is misreported.
- Defender (big-pickle, ses_dd31f0d44ffePwHjYFhNYCI8YD) confirmed the exact
  repro failure (`reported 1.0 expected 0.25`, exit 1), added two tests to the
  EXISTING `tests/unit/test_object_cache.py` (2 failed before the fix), and
  added `update_hit_rate()` to both `MemoryCache.get_stats()` and
  `ObjectCache.get_stats()`. Public API unchanged.
- Commit: `cf66180 fix(cache): refresh hit rate in memory and object cache stats (RT-R3-001)`
  (2 files: `src/services/optimization/backends.py` +2, `tests/unit/test_object_cache.py` +33).
- hy4 verification: repro `reported 0.25 expected 0.25`, exit 0;
  `pytest tests/unit/test_object_cache.py tests/unit/test_caching_optimizer.py tests/unit/test_disk_cache_counter.py -q`
  -> `25 passed`; commit touches only the two intended files.
- Status: fixed.

## R4 - attacker big-pickle - no finding

- Session: ses_dd31b04a2ffetMpWk97U5oy42d. Result:
  `NO NEW REPRODUCIBLE FINDING`. Probes and why they were rejected:
  1. `PartialCitationScanner` decoy key - nested `citations` can be selected
     on a whole-buffer feed, but `additionalProperties: false` and incremental
     `feed` make it unreachable in the real stream; unvalidated `doc_id` is
     dropped by `_filter_stream_cite_items`.
  2. `MemoryCache.clear()` byte accounting - a self-check showed a second
     `set` evicting the first item, but `CacheManager.clear()` has no
     production caller; pipeline invalidation only calls
     `semantic_cache.clear()` (`pipeline_builder.py:630`).
  3. `get_retrievers()` pin-after-get TOCTOU - no `await` between
     `get_or_build` and `pool.pin()`, and `BaseResourcePool.put()` does not
     yield (`:292`); `get_or_pin` already pins atomically (`:950`, `:981`).
  4. RT-R3 regression check - `31 passed` for partial-citation and hygiene
     tests; hit-rate paths unchanged, symptom not reproducible.
- No code/test change, so no commit for this attack round (protocol rule 4).

## R5 - attacker hy4 (none variant) - confirmation probe

- Session: ses_dd30249c5ffe1lYPIbQofgk43W. Different surfaces from R4:
  session/**, build_state.py, chunking.py, semantic_chunker.py,
  document_hydrator.py, common/**, config.yml, test_session_*.py.
- Result: `NO NEW REPRODUCIBLE FINDING`. Probes: (1) session manager
  get/set/delete/tombstone, dirty-key + versioned sync, eviction, message
  trimming - 54 session tests pass, no stale-snapshot or alias defect;
  (2) build_state monotonicity, terminal stickiness, RT-R2-001 guard - no
  adjacent defect; (3) chunking/semantic_chunker/document_hydrator token limits
  and bbox fallback - correct or intentionally heuristic; (4) common/** and
  config.yml - final-answer inner-quote truncation is pinned as intended and
  `recover_final_answer` has no production caller, so not user-visible.
- No code/test change, so no commit for this attack round (protocol rule 4).

## Dryness decision

R4 (big-pickle, broad API/graph/pipeline/resource/cache/hygiene surfaces) and
R5 (hy4 none, disjoint session/build/chunking/common/config surfaces) both
returned `NO NEW REPRODUCIBLE FINDING`. Two opposite models, disjoint surfaces,
two consecutive dry rounds. Observed stopping point: N=5 rounds. Findings did
not dry after R3, so N=3 would have been premature.

## Experiments and recommendations

| Experiment | Setup | Observed | Recommendation |
| --- | --- | --- | --- |
| First attacker order | Same brief to big-pickle, hy4 none, hy4 high | 1/1/1 finding, all the same coord batch TTL. big-pickle's repro self-asserts (exit 1); hy4 variants print expected/actual without assert. | big-pickle first, on repro-quality tie-break only. Evidence is weak (one defect, n=1). R1 still ran hy4 first because the operator's protocol fixed that default. |
| hy4 variant | none vs high on the same defect and brief | none gave the shortest command with explicit expected/actual; high gave a three-way single/batch/sync contrast; both cost 0 USD and found the same defect. | Use none by default; reserve high for contested findings. No quality difference was measured, so this is a weak recommendation. |
| Round limit N | Alternate attackers until findings dry | R1-R3: one finding each. R4 and R5: zero findings each on disjoint surfaces. | N=5 with a stop rule of two consecutive dry rounds by opposite models on disjoint surfaces. |
| Attack surface priority | Which surfaces produced reproducible failures | Cache paths (coord TTL, hit-rate stats) and session build state (stale finalize) produced all 3 findings. API/SSE, graph/citations, resource manager, chunking, common/config, and hygiene produced none under R4/R5 probing. | Prioritize cache and session state in future rounds. |
| Isolation | Actually created both forms | `worktree_create` produced a detached HEAD; `git switch -c` was needed. A plain `git branch` gave no directory and would share main's checkout. The worktree lacked the flashrank cache and hit a 120s download timeout. | Worktree plus explicit named branch. Copy shared model caches into the worktree before running gates. |

## Residual risks

- Baseline forced gate was RED from transient pip-audit network failure and a
  missing flashrank cache in the fresh worktree. Both were environmental; a
  clean checkout without the cache can still hit the 120s timeout in
  `test_preload_warmup.py`.
- No live E2E with a real PDF and real Ollama models was run; findings were
  closed at unit/integration/gate level.
- Two R4/R5 candidates were rejected because no production caller exists:
  `MemoryCache.clear()` byte accounting and `recover_final_answer` escaped-quote
  truncation. They become defects if a caller is added later.
- Public API and observable contracts were kept unchanged; autoscroll structure
  was never touched, per the operator's no-touch decision.

## Final gate

Clean run at HEAD 06b4406 with no concurrent work:
`python scripts/maintenance/ci_parity.py --stage pre-push --force-all`
-> `EXIT=0`, `All gating checks PASSED in 225.4s (budget 900s)`.
Per-step: ruff-check 0.2s PASS, ruff-format 0.1s PASS, mypy 8.8s PASS,
docs-drift 0.7s PASS, bandit 7.4s PASS, pip-audit 111.5s PASS,
import-sweep 13.9s PASS, integration 38.3s PASS
(214 passed, 1 skipped, 2 xfailed), unit+coverage 164.4s PASS
(1918 passed, 2 skipped, coverage 83.45% vs gate floor 70).
Baseline had pip-audit and unit+coverage RED from environmental causes; final
run is fully green and no baseline-PASS gate regressed.
Result: objective completion. All 3 findings fixed and cross-verified, R4/R5
dry, zero reproducible failures on reattack, zero gate regression.
