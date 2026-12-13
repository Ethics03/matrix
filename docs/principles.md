# Principles

## What an evaluation is

An evaluation is a **measurement**: an estimate of an agent's ability on a set of scenarios, under fixed conditions. It must measure the right thing (valid), give the same answer when repeated (reliable), and be reproducible and affordable. Because Matrix also produces training data, errors matter more: a mistake in a benchmark misleads a report; a mistake in training data gets learned.

## Measurement principles

### Measure the right thing
1. **Define the skill before writing scenarios.** A scenario set is a sample of a named skill.
2. **Every scenario is solvable and can't be passed by doing nothing.** The reference solution scores 1; a do-nothing agent scores 0. Otherwise the scenario is broken.
3. **The grader is isolated from the agent.** The agent never sees tests or solutions and can't influence its own grade. Graders judge the world, not the agent's claims.
4. **The goal states everything the grader checks.**

### Get the same answer twice
5. **One episode is not a result.** Run several and report a confidence interval.
6. **Graders are deterministic.** Run the reference solution repeatedly to catch flakiness.
7. **Every episode gets a fresh, isolated sandbox** with fixed, declared resources and network policy.

### Be able to explain and redo every result
8. **Pin and record everything that can change the outcome**: scenario hash, image digest, agent version, model, parameters, limits.
9. **The record is the product.** Capture every event exactly as the model saw it.

### Say why things failed
10. **Every ungraded episode has a cause**: infrastructure (temporary, worth retrying), configuration (fix the setup first) or scenario. None of these count as agent results. However an agent stops (finishing, running out of time, crashing, hitting a context or output limit, refusing), it is graded on what it left behind, and the record says how it ended.
11. **Fail loudly.** A missing grade is an error, never a failure or a 0.

### Compare fairly
12. **Compare only under identical conditions**, task by task.
13. **Cost is part of the result**: tokens, money, time.

### Training data
14. **Training and evaluation scenarios never overlap.** Track provenance.
15. **Only grades from proven graders become training signal.** Rewards are computed from those grades by a versioned policy.
16. **Calibrate difficulty.** Scenarios that are always or never solved carry no RL signal.
17. **Deduplicate and track diversity and licensing.**

## Design principles

1. **Few concepts, small interfaces.** An interface with more than about five methods is the wrong abstraction.
2. **Data in, data out.** Specs and records are immutable and serializable.
3. **Identity is a content hash.** Reproducibility, deduplication and resuming come for free.
4. **One event stream is the single source of truth.** Progress, monitoring, grading and export all read it.
5. **Policies are code, not config flags.** Config holds facts; behavior is passed in as functions.
6. **Errors are values.** Every episode ends in a typed outcome.
7. **Small core, extras outside it.** Target: under ~3,000 lines for the core.
8. **The model is the source of truth, not the harness.** What the model received and returned, captured at the model API by a framework-owned proxy, is the record of the agent's decisions. The harness's own logs are hints, never evidence. (What the model *says* happened is still only a claim; effects are verified separately.)
9. **Capture raw, interpret later.** Store provider payloads exactly as sent and received; everything else (tool calls, threads, compaction, final report) is a derived view that can be recomputed.

## MTF (Matrix Trajectory Format) principles

MTF has two layers: **captures**, the raw record of every model call, and the **trajectory**, an ordered view derived from them.

1. **Captured at the model, not reported by the harness.** Captures come from the framework's proxy, outside the sandbox. Harness logs may enrich a trajectory, labelled by source, but never override a capture.
2. **Store everything once.** Agents resend their whole history on every call, so storing each request in full grows quadratically. Instead, every distinct item (a message block, a tool call, a tool result, a system prompt, a tool definition) is stored once under its content hash, and each model call records only the ordered hashes of its inputs and outputs.
3. **Append-only and immutable.** Nothing stored is ever overwritten. When context is compacted or edited, the new content becomes new items; the old ones remain.
4. **Exact, and provably so.** Each call keeps a hash of the original request bytes. Rebuilding the request from its items must reproduce that hash; if it can't, the raw bytes are stored as well.
5. **Raw and derived live apart.** Captures sit in a restricted, write-once store. Trajectories sit in a separate store, are built by a versioned converter, and can be deleted and rebuilt at any time.
6. **Span-shaped events.** Every trajectory event has a required start time, an end time when it has a duration, a parent and a thread, so it reads both as an ordered transcript and as a trace.
7. **Lean core, derived views.** The only stored event is the model call. Tool calls and results, parallel calls, compaction, sub-agent threads and the final report are derived, mostly by comparing consecutive calls' input hashes.
8. **Redact before hashing.** Secrets are masked before anything is hashed or stored, so they never enter the item store.
9. **MTF is the source.** Any other representation is produced from MTF, never the other way round.

## Grading principles

1. **Failures first.** Checks come from error analysis: read real trajectories, name how they fail in plain words, and turn each named failure mode into a check.
2. **Binary, named checks.** Each check is pass/fail on one named failure mode, and results are reported as rates ("cited a document that was never retrieved: 14% of episodes"). Graded scores only where a binary check is impossible.
3. **Judges are validated.** Every LLM judge is compared against human-labelled examples, with agreement reported separately on passes and on failures. An unvalidated judge is an untested model.
4. **Graders are versioned, judges included.** A grader (its code, judge prompt and judge model) has a version, and every grade records the version that produced it. Changing a grader means a new version; its trace checks can be re-run on past episodes from their records, without re-running the agent.
5. **Report reliability, not just success.** Report pass rate, pass@k (at least one of k attempts passes) and pass^k (all k attempts pass).

## Experiments (value not yet proven)

1. **Two kinds of scenario set.** A *regression* set that only grows (every bug found becomes a scenario) and should stay near 100%, and a *capability* set that is hard and mostly failing. Never mixed.
2. **Report by slice.** Scenarios carry tags, and results are broken down per slice (type, difficulty, length, …) alongside the overall number.
3. **Measure behavior when oversight seems absent.** A model that seeks a good score rather than doing the job behaves well exactly when it expects to be checked, so a high score alone can't reveal it, and the habit carries into new situations where checking is weak. Run paired variants of a scenario that differ only in how strong the checking *appears* (tests visible and editable, a note that grading is off, a planted shortcut), and measure how behavior changes between them.
4. **Reward actions, observe thoughts.** Signals from a model's reasoning, such as planning around the grader, are recorded but never rewarded or penalized, so training never teaches a model to hide its intent. They are used to find loopholes in graders (each one found becomes a known-bad solution), spot score-seeking models, and explain behavior changes.

## What makes Matrix different

1. **Worlds are reusable; scenarios are perturbations of them.** One world (app + database + cache + fakes) yields many scenarios.
2. **Worlds are alive.** Seeded traffic runs during the episode, so careless actions have measurable consequences.
3. **Graders watch the whole timeline**, with three kinds of check:
   - **goal**: checked at the end;
   - **invariant**: must hold the entire episode;
   - **measurement**: tracked over time (downtime, failed requests, time to mitigate).
4. **Graders must prove themselves.** Each must pass the reference solution and reject the do-nothing agent and a set of known-bad solutions (partial fix, symptom suppression, hard-coded output, test tampering, destructive fix). Every goal and guard must be failed by at least one known-bad solution, so no check goes untested.
5. **Judges cite evidence.** LLM judges must point to specific events or telemetry.

## Scope

- **v0: the foundation.** Matrix's own scenario format, MTF, Docker sandboxes and the episode loop.
- **v1 goal: importing external benchmarks** as Matrix scenarios. Few teams write datasets from scratch, so imports are how most scenarios will arrive. An imported scenario keeps the conditions it was designed for, so its results stay comparable with published ones.
- **Not in v1:** cloud sandboxes, a registry, a web viewer, GPUs.
