# U6: explicit Planner configuration

Local CPU validation passed; E3 serving validation remains pending. U7 supplies
the complete standalone store/startup path. This intermediate commit does not
make the new server option a complete serving profile by itself.

The selected linear-hull solver and nine supporting modules now live beside the
U5 core implementations. Old module spellings are identity-preserving imports.
Solver bodies are preserved apart from import relocation and explicit demand
configuration propagation through the constructor chain. An ancestor previously
read demand environment variables even when a descendant had explicit settings;
the explicit path now passes the same DemandPosteriorConfig all the way down.
Legacy AB callers without an explicit argument retain their environment behavior.

`DeferixConfig` is a frozen JSON-backed configuration referenced by
`ServerArgs.deferix_config_path`. Runtime constructs a frozen `PlannerSettings`
and passes a spawn-safe worker target directly to AsyncABWorker. Normal callers
retain the existing default target. submit/_dispatch/advance are unchanged: one
busy job and one replaceable pending job, with the same result-consumption order.

Coverage augmentation happens immediately before submit; rank zero validates
coverage immediately after advance and before TP broadcast. Stale rejection
precedes the original accept body. Runtime plan reuse is an explicit per-planner
option using the original cache contents/key/eviction rules, not an installed
class wrapper. Old install() remains only for compatibility tests/launchers.

Validation: 57 worker/boundary/solver tests (402 subtests), configuration and
parent-planner environment isolation (10 collected tests including worker tests),
74 existing Runtime tests, and 7 legacy Factor-aware posterior tests passed.
The first legacy run used frequency mode against a posterior-only expectation;
the separate posterior run passes. An early boundary fixture incorrectly removed
a selected Factor source; its corrected legal layout passed. Raw failed attempts
are retained. Spawn, persistent solver reuse, exceptions and actual old/new menus
are exercised on CPU; no GPU or performance claim is made.

Restore the selected checkpoint and this core revision, then apply U1-U5 and U6
support overlays in order. Exact support hashes and test logs are versioned here.
U7 observation/reporting drafts are not part of this commit. No formal progress
archive or default-baseline switch was performed.
