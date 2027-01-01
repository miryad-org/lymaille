# lymaille

Library to run an LLM as a durable work agent: persistent sessions, a Rhai scratchpad, lazily discovered toolsets.

## Two layers

Raw capabilities (`Capabilities`) are the modules of `vynil-core` and of `miryad-connectors` compiled by the Cargo
features listed below, plus the host's own modules and MCP modules. They are never shown to the productive LLM: they
only exist as dependencies of toolsets. The visible face of a capability is a presentation toolset, collected into a
`Presentation`. The session's `ToolsetContext` lists the toolsets of the session (`select_toolsets`) and is the only
place where access rights live: an agent definition carries no module list, and a subagent can only restrict the
context's list.

## Feature flags

- `rig` (on by default): OpenAI-compatible inference adapter over `rig-core`.
- `mcp-http` (on by default): real MCP connector over streamable HTTP. The host installs its own rustls provider.
- `embedder` (off by default): text embedding port (`Embedder`, its `rig` client, a deterministic test embedder and an
  adapter that makes an `Embedder` usable as the model of a `rig` vector index) and semantic search of Memory (`search`
  function of each Memory module) and of skills (`query` argument of the `skill` tool). The host builds and maintains
  the indexes behind the `SemanticSearch` port; the library stores no vector and never reindexes by itself.
- `ts-rs` (off by default): TypeScript derivation of the definition types. The library writes no TypeScript file.
- `fs`, `shell`, `password`, `quantity`, `crypto`, `http`, `oci`, `diag` (all off by default): relays of the
  `vynil-core` features of the same name, compiled into `Capabilities`.
- `feeds`, `prometheus`, `loki` (all off by default): relays of the features of the same name of `miryad-connectors`
  (since 0.11.0), compiled into `Capabilities`.

## Breaking changes in 0.12.0

- A tool result of an MCP server that reads entirely as a JSON object or array is returned as that value, not as
  text. `json_decode` accepts such a value and returns it unchanged.
- A request that exceeds its delay is `McpError::TimedOut` and is never retried.

## Breaking changes in 0.11.0

- The `feeds`, `prometheus` and `loki` connectors come from `miryad-connectors` 0.1 instead of `vynil-core`: the feature
  names of this crate and the module names in the registry do not change, but the crate behind them does.
- `Capabilities::with_prometheus` and `Capabilities::with_loki` take a `miryad_connectors::query_client::QueryClient`,
  built by the host, instead of a `vynil_core::query_client::QueryClient`. The features `feeds`, `prometheus` and `loki`
  of `vynil-core` are no longer activated by this crate; `vynil-core` is required at 0.11.

## Changed in 0.11.0

- `TurnConfig::with_step_save`: after every iteration that appended its tool results, and while the lease is not
  lost, the runner calls the `TurnRunner::with_before_save` hook and then saves a copy of its state where the images
  of the running turn are marked withheld, so that the host can read the session during the turn. The state the
  runner keeps is not marked: the save at the end of the turn decides the definitive mark. A step save that fails is
  logged with a fixed message and never fails the turn; without `with_step_save`, nothing changes. A cancelled turn, or
  one that lost its lease, takes no step save: the signal is read again right after the tool results, even when the
  script that raised it still reached its end.

## Breaking changes in 0.7.0

- `watch` is now a native module name: a toolset named `watch` is refused. `NATIVE_MODULE_NAMES` has twelve entries and
  `native_modules` lists `NativeModule::Watch` for a work agent.
- A `Work` session mounted through `SessionHost` needs `with_events`, which equips `watch`; without it the mount fails with
  `Unequipped` naming `watch`, unless the host calls `without_module("watch")`.
- With `with_events`, `restore_delegation` is mandatory when a session is resumed: the facade harvests the collections as
  they are, so skipping it replaces the persisted watchers and timers with empty ones.

## Changed in 0.7.0

- New Rhai module `watch` (`watch_module`, `WatchSettings`) for the work agent: `on`, `launch_on`, `after`, `every`,
  `list`, `remove`, `remove_timer`. `launch_on` exists only when the host allows turn launches (refused by default).
  Defaults the host can change: 20 watchers, 20 timers, periods of at least 60 seconds, 2,000 characters per predicate and
  per text. A timer alone notifies nothing: a watcher on the `timer` source has to catch it.
- `SessionHost::with_watch` sets those limits. What the agent arms during a turn is persisted with that turn.
- `TurnRunner::with_before_save`: a hook called on the state just before it is saved. It has a single slot, which the
  facade uses.
- `serde_json` is required at 1.0.157 or later (RUSTSEC-2026-0649).

## Breaking changes in 0.6.0

A soft source break, so 0.6.0 and not 0.5.3 (Cargo would serve a 0.5.3 to every `^0.5.2` dependent):

- `WatcherSet::watchers()` returns `Vec<Watcher>` instead of `&[Watcher]` (the set is now shared behind a lock). A binding typed
  `&[Watcher]` becomes `&[_]` (or call `.as_slice()` on the `Vec`); `.iter()`, `.len()` and `for` loops are unchanged.
- `WatcherSet::add` and `remove`, and `SessionHost::runner` / `restore_runner`, take `&self` instead of `&mut self` / `self`: method calls
  still compile, but a `let mut` that no longer needs `mut` now warns (an error under `#![deny(warnings)]`), and the UFCS form
  `SessionHost::runner(host, state)` with an owned `host` no longer compiles. `with_budget`, `with_max_steps` and `with_overrun` lose
  `const`.
- A facade mounts one runner: a second `runner` on the same `SessionHost` returns `InvalidToolset` (the provider and the stores are consumed);
  build one facade per session and share the `Arc` equipment.

## Changed in 0.6.0

- `SessionState` persists the timers of a session (`timers()`, `set_timers`; an older document reads back with no timers) so that a missed
  deadline fires once, with its delay, after a restore (`agent-sessions/delegation#FR-12`).
- `SessionHost` covers the whole delegation: `with_events` (watchers, timers and the event hub), `with_mcp_pump`, `tick(now)` — it advances the
  limiter and the timers, drains the MCP notifications without ever blocking, and returns a `TickReport` whose `TurnLaunch` entries are the
  `WatcherAction::LaunchTurn` requests the host decides to honour (the library never starts a turn by itself) — and `restore_delegation`, which
  restores watchers and timers all or nothing. `attach_timers` is taken over by the facade.
- `McpConnector::try_next_notification` (default `None`), `TimerSource::to_values` / `restore_values`, `WatcherSet::restore_from`,
  `TurnRunner::with_inbox`.
- The content of an MCP notification never reaches the model: a watcher injects its own fixed text, and the notification parameters are masked
  before they reach the hub.

## Changed in 0.5.2

- `TurnRunner::run_turn_until(message, cancel, stop)`: after the tool results of an iteration, a true `stop` ends the
  turn `Valid`, without another request to the model; a cancellation during the tools still wins. `run_turn` is
  `run_turn_until` with a condition that is never true.
- `run_batch` plays its turns through `run_turn_until`, stopping once the result collector is concluded: an accepted
  submission no longer costs a closing request, the turn ends on the tool result and its response is the masked
  content of the last assistant message (usually empty). A sub-agent may now be given several iterations per turn
  (`with_max_steps`) and explore before submitting. When a turn allowed more than one iteration, hosts see one request fewer per accepted submission.

## Fixed in 0.5.1

- 0.5.0 is yanked. Through `SessionHost`, a context that did not bind the `user` (or `shared`) role, or bound it to a
  blank reference, gave the Memory level an empty scope reference, so every user of such a host shared one Memory. The
  facade now refuses the whole mount when a mounted Memory level has no bound reference (`ToolsetsError::Unequipped`), and every Memory module refuses calls on a `user` or `shared` scope without
  reference, for hosts that compose by hand too. The facade reads the scope references from the `user` and `shared`
  roles of the context.

## Breaking changes in 0.5.0

- `History::push`, `History::push_user_during_turn` and the state mutators take a `Timestamp`: messages are stored with
  their instant, under format 1.2. A 1.1 state still loads and its messages keep no invented instant.
- `SemanticIndex::new` takes the `SemanticSearch` port the host implements; the `rig` index is passed through
  `SemanticIndex::from_rig`.
- `TurnRunner::new` opens a `Restore` segment when the `SegmentContext` it is given differs from the last persisted
  one. Only the `Compaction` boundary cuts the history: a restore boundary is a mark, never a cut.
- `Redactor` is `Clone`, to share one masker between the consumers of a mount.

Additions: `ToolsetContext::role_references` exposes the role bindings; the skill name `rhai-pad` is reserved and
rejected at registration; `SessionHost` (`src/host.rs`) is a mounting facade over the session collaborators. The facade
refuses to mount when a module of the nature's table has no host equipment (`ToolsetsError::Unequipped`), unless the
host withdraws it with `SessionHost::without_module`; a toolset that fails assembly is set aside alone and reported by
`EventKind::ToolsetOmitted`. `SessionMeta::with_presentation` replaces the toolsets and skills of a metadata. Event logs
written by 0.5.0 may hold `ToolsetOmitted`, which a 0.4 reader cannot deserialize.

Requires Rust 1.95.0 or later, edition 2024.

Licensed under [BSD-3-Clause](LICENSE).
