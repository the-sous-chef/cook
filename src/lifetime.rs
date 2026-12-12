use std::{
    fmt,
    str::FromStr,
    sync::{Arc, Mutex},
    time::Duration,
};

use serde::{Deserialize, Serialize};
use tokio::{sync::Notify, time::Instant};

pub(crate) const TTL_HEADER: &str = "x-cook-ttl";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub(crate) struct Ttl(Duration);

impl Default for Ttl {
    fn default() -> Self {
        Self(Duration::from_secs(300))
    }
}

impl FromStr for Ttl {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let (number, scale) = if let Some(number) = value.strip_suffix('s') {
            (number, 1)
        } else if let Some(number) = value.strip_suffix('m') {
            (number, 60)
        } else if let Some(number) = value.strip_suffix('h') {
            (number, 3600)
        } else {
            (value, 1)
        };
        if number.is_empty() || !number.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(
                "TTL must be whole seconds or use s, m, or h (such as 30s or 5m); use 0 to disable"
                    .into(),
            );
        }
        let seconds = number
            .parse::<u64>()
            .ok()
            .and_then(|number| number.checked_mul(scale))
            .ok_or("TTL is too large")?;
        let duration = Duration::from_secs(seconds);
        Instant::now()
            .checked_add(duration)
            .ok_or("TTL is too large")?;
        Ok(Self(duration))
    }
}

impl TryFrom<String> for Ttl {
    type Error = String;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}

impl From<Ttl> for String {
    fn from(value: Ttl) -> Self {
        value.to_string()
    }
}

impl fmt::Display for Ttl {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}s", self.0.as_secs())
    }
}

#[derive(Clone)]
pub(crate) struct Lifetime(Arc<Inner>);

struct Inner {
    state: Mutex<State>,
    changed: Notify,
}

struct State {
    ttl: Ttl,
    idle_since: Instant,
    active: usize,
    expired: bool,
}

/// Held until a control operation or the entire inference response finishes.
pub(crate) struct Activity(Lifetime);

impl Lifetime {
    pub fn new(ttl: Ttl) -> Self {
        Self(Arc::new(Inner {
            state: Mutex::new(State {
                ttl,
                idle_since: Instant::now(),
                active: 0,
                expired: false,
            }),
            changed: Notify::new(),
        }))
    }

    pub fn begin(&self, ttl: Option<Ttl>) -> Option<Activity> {
        let mut state = self.0.state.lock().unwrap();
        if state.expired {
            return None;
        }
        if let Some(ttl) = ttl {
            state.ttl = ttl;
        }
        state.active += 1;
        self.0.changed.notify_one();
        Some(Activity(self.clone()))
    }

    pub async fn expired(&self) {
        loop {
            let changed = self.0.changed.notified();
            let deadline = {
                let mut state = self.0.state.lock().unwrap();
                if state.active == 0 && !state.ttl.0.is_zero() {
                    let deadline = state.idle_since + state.ttl.0;
                    if deadline <= Instant::now() {
                        // Serialize expiry with new requests so shutdown cannot race
                        // with accepting an inference request or changing its TTL.
                        state.expired = true;
                        return;
                    }
                    Some(deadline)
                } else {
                    None
                }
            };
            if let Some(deadline) = deadline {
                tokio::select! {
                    _ = changed => {},
                    _ = tokio::time::sleep_until(deadline) => {},
                }
            } else {
                changed.await;
            }
        }
    }
}

impl Drop for Activity {
    fn drop(&mut self) {
        let mut state = self.0.0.state.lock().unwrap();
        state.active -= 1;
        if state.active == 0 {
            state.idle_since = Instant::now();
        }
        self.0.0.changed.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::time::advance;

    fn watch(lifetime: &Lifetime) -> tokio::task::JoinHandle<()> {
        let lifetime = lifetime.clone();
        tokio::spawn(async move { lifetime.expired().await })
    }

    #[test]
    fn ttl_defaults_and_validation() {
        assert_eq!(Ttl::default(), "5m".parse().unwrap());
        assert_eq!("300".parse::<Ttl>().unwrap(), Ttl::default());
        assert_eq!("1h".parse::<Ttl>().unwrap().0.as_secs(), 3600);
        assert!("0".parse::<Ttl>().unwrap().0.is_zero());
        for value in [
            "",
            "-1",
            "+1",
            "1.5m",
            "1d",
            "forever",
            "18446744073709551615h",
            "18446744073709551615s",
        ] {
            assert!(value.parse::<Ttl>().is_err(), "accepted {value}");
        }
        assert!(serde_json::from_str::<Ttl>("\"18446744073709551615s\"").is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn default_expires_after_five_idle_minutes() {
        let lifetime = Lifetime::new(Ttl::default());
        let expired = watch(&lifetime);
        advance(Duration::from_secs(299)).await;
        assert!(!expired.is_finished());
        advance(Duration::from_secs(1)).await;
        expired.await.unwrap();
        assert!(lifetime.begin(None).is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn idle_time_starts_when_the_last_request_finishes() {
        let lifetime = Lifetime::new(Ttl::default());
        let first = lifetime.begin(None).unwrap();
        let second = lifetime.begin(None).unwrap();
        let expired = watch(&lifetime);
        advance(Duration::from_secs(600)).await;
        drop(first);
        advance(Duration::from_secs(600)).await;
        assert!(!expired.is_finished());
        drop(second);
        advance(Duration::from_secs(299)).await;
        assert!(!expired.is_finished());
        advance(Duration::from_secs(1)).await;
        expired.await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn clients_can_disable_and_reconfigure_an_existing_timer() {
        let lifetime = Lifetime::new("1s".parse().unwrap());
        let expired = watch(&lifetime);
        drop(lifetime.begin(Some("0".parse().unwrap())).unwrap());
        advance(Duration::from_secs(3600)).await;
        assert!(!expired.is_finished());
        drop(lifetime.begin(None).unwrap());
        advance(Duration::from_secs(3600)).await;
        assert!(!expired.is_finished());
        drop(lifetime.begin(Some("10s".parse().unwrap())).unwrap());
        advance(Duration::from_secs(9)).await;
        assert!(!expired.is_finished());
        advance(Duration::from_secs(1)).await;
        expired.await.unwrap();
    }
}
