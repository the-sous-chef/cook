use std::{
    io::{self, IsTerminal, Read, Write},
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

use crate::{
    Config,
    lifetime::{TTL_HEADER, Ttl},
    security,
};

pub(crate) fn read_prompt(argument: Option<String>) -> Result<String> {
    let prompt = match argument {
        Some(prompt) => prompt,
        None => {
            let mut stdin = io::stdin();
            ensure!(
                !stdin.is_terminal(),
                "A prompt is required; use cook run lfm3 \"prompt\" or pipe text to stdin"
            );
            let mut prompt = String::new();
            stdin
                .read_to_string(&mut prompt)
                .context("Cannot read prompt from stdin as UTF-8")?;
            prompt
        }
    };
    ensure!(
        !prompt.trim().is_empty(),
        "A non-empty prompt is required; pass a prompt argument or pipe text to stdin"
    );
    Ok(prompt)
}

#[derive(Deserialize)]
struct Completion {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: Message,
}

#[derive(Deserialize)]
struct Message {
    content: Option<String>,
}

pub(crate) async fn run(
    config: &Config,
    model: &str,
    prompt: &str,
    ttl: Option<Ttl>,
) -> Result<()> {
    let key = security::read(&config.home.join("api-key"))?.context("Cook API key is missing")?;
    let mut request = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(2))
        .timeout(Duration::from_secs(1800))
        .build()?
        .post(format!("{}/v1/chat/completions", config.endpoint()))
        .bearer_auth(key.trim())
        .json(&serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": false,
            "n": 1,
        }));
    if let Some(ttl) = ttl {
        request = request.header(TTL_HEADER, ttl.to_string());
    }
    let response = request
        .send()
        .await
        .context("Cannot generate text through the Cook API")?;
    let status = response.status();
    let bytes = response
        .bytes()
        .await
        .context("Cannot read inference response")?;
    if !status.is_success() {
        let error: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_default();
        let message = error["error"]["message"]
            .as_str()
            .unwrap_or("Cook API request failed");
        bail!("Inference failed ({status}): {message}");
    }
    let completion: Completion =
        serde_json::from_slice(&bytes).context("Invalid text response from the Cook API")?;
    let text = completion
        .choices
        .into_iter()
        .next()
        .and_then(|choice| choice.message.content)
        .context("Inference response contains no text")?;

    // Buffer the response so errors never publish a partial result to clients.
    let mut stdout = io::stdout().lock();
    stdout.write_all(text.as_bytes())?;
    if !text.ends_with('\n') {
        stdout.write_all(b"\n")?;
    }
    stdout.flush()?;
    Ok(())
}
