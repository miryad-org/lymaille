//! The persistence chain of `agent-sessions/delegation#AC-6`, seen from outside the crate: the host reads the timers
//! from `TimerSource::timers`, writes them as opaque JSON values into the session state, saves and reloads the state,
//! then hands the values back to `TimerSource::restore`, which fires the timers whose trigger has passed. The state
//! never interprets them; the firing behavior belongs to `delegation` and is only exercised here as the far end of
//! the chain (`miryad-org/lymaille#31`).

// The harness denies `unused_crate_dependencies`, which also checks the externs of this test crate: every direct
// dependency is named here, the way `src/lib.rs` does for the library. Optional ones follow the same feature gates.
use base64 as _;
use handlebars as _;
use jsonschema as _;
use lymaille as _;
use rhai as _;
use rustls as _;
use serde as _;
use serde_json as _;
use thiserror as _;
use tokio as _;
use tokio_util as _;
use tracing as _;
use vynil_core as _;
use yaml_serde as _;

#[cfg(feature = "embedder")]
use futures_core as _;
#[cfg(feature = "mcp-http")]
use http as _;
#[cfg(feature = "diag")]
use kube as _;
#[cfg(any(feature = "feeds", feature = "prometheus", feature = "loki"))]
use miryad_connectors as _;
#[cfg(any(feature = "rig", feature = "embedder"))]
use rig_core as _;
#[cfg(feature = "mcp-http")]
use rmcp as _;
#[cfg(feature = "ts-rs")]
use ts_rs as _;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::time::Duration;

    use lymaille::EventSource as _;
    use lymaille::{AgentRef, SessionId, SessionState, Timer, TimerSource, Timestamp};

    fn at(millis: u64) -> Timestamp {
        Timestamp::from_millis(millis)
    }

    // Chain of agent-sessions/delegation#AC-6: timers read from a TimerSource survive a state save and reload, and
    // fire their missed events when they are handed to TimerSource::restore.
    #[test]
    fn timers_survive_the_state_and_fire_at_restore() {
        let source = TimerSource::new();
        source
            .add(Timer::deadline("daily", at(1000)))
            .expect("the deadline timer is accepted");
        source
            .add(
                Timer::periodic("heartbeat", Duration::from_millis(1000), at(1000))
                    .expect("a periodic timer of 1000 ms is accepted"),
            )
            .expect("the periodic timer is accepted");

        let values: Vec<serde_json::Value> = source
            .timers()
            .expect("the timers are readable")
            .iter()
            .map(|timer| serde_json::to_value(timer).expect("a timer serializes"))
            .collect();
        assert_eq!(values.len(), 2, "both timers must be readable for persistence");

        let mut state = SessionState::new(
            SessionId::new("s-timers").expect("a non-empty text makes a session identifier"),
            AgentRef::new("main-agent", "sha-1"),
            "k8s-context",
            BTreeMap::new(),
            at(0),
        );
        state.set_timers(values);

        let text = state.to_json().expect("a state with timers must serialize");
        let restored = SessionState::from_json(&text).expect("the text written by to_json must load");

        let timers: Vec<Timer> = restored
            .timers()
            .iter()
            .map(|value| serde_json::from_value(value.clone()).expect("the persisted timers deserialize"))
            .collect();
        assert_eq!(
            timers,
            source.timers().expect("the original timers are readable"),
            "the timers reread from the state must equal the ones written into it"
        );

        let reloaded = TimerSource::new();
        reloaded
            .restore(timers, at(5000))
            .expect("the reread timers are accepted by restore");
        let events = reloaded.drain().expect("drain succeeds");

        let fired: Vec<(&str, u64)> = events
            .iter()
            .map(|event| {
                assert_eq!(event.source(), "timer", "timer events come from the timer source");
                assert_eq!(event.name(), "due", "the event of a timer is named `due`");
                (
                    event.data()["id"].as_str().expect("the event names its timer"),
                    event.data()["late_ms"]
                        .as_u64()
                        .expect("the event carries its lateness in milliseconds"),
                )
            })
            .collect();
        assert!(
            fired.contains(&("daily", 4000)),
            "the missed deadline must fire exactly once with a lateness of 4000 ms, got {fired:?}"
        );
        let heartbeat_count = events
            .iter()
            .filter(|event| event.data()["id"] == serde_json::json!("heartbeat"))
            .count();
        assert_eq!(
            heartbeat_count, 1,
            "the periodic timer missed several times must fire exactly once at restore, got {events:?}"
        );

        let kept = reloaded.timers().expect("the timers are readable after restore");
        assert_eq!(
            kept.len(),
            1,
            "the fired deadline disappears and only the periodic timer remains, got {kept:?}"
        );
        assert_eq!(
            kept[0].trigger(),
            at(6000),
            "the periodic timer re-arms on the next multiple of its period strictly after the restore instant"
        );
    }
}
