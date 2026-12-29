use std::{
    env,
    io::{self, IsTerminal, Write},
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use unicode_width::UnicodeWidthStr;

use crate::{
    Config, ModelName, Request, connect_if_running, controller, exchange,
    history::{self, History, Quantization},
    recipe::{SHORT_VERSION, Source},
};

#[derive(Deserialize)]
struct TableModel {
    name: String,
    recipe_version: Option<String>,
    running_version: Option<String>,
    source: Option<String>,
    revision: Option<String>,
    file: Option<String>,
    parameter_size: Option<String>,
    size_bytes: Option<u64>,
    quantization: Option<Quantization>,
    recipe_quantization: Option<String>,
    context_length: Option<u32>,
    engine: Option<String>,
    status: String,
    ready_at: Option<u64>,
    last_used: Option<u64>,
}

impl TableModel {
    fn weights(&self) -> Option<(&'static str, String)> {
        // Validate catalog data before putting it inside a terminal escape sequence.
        let source = Source {
            id: self.source.clone()?,
            revision: self.revision.clone()?,
            file: self.file.clone(),
        };
        source.validate().ok()?;
        let repo = format!("https://huggingface.co/{}", source.id);
        let url = match source.file {
            Some(file) => format!("{repo}/blob/{}/{file}", source.revision),
            None => format!("{repo}/tree/{}", source.revision),
        };
        Some(("huggingface", url))
    }
}

pub(crate) async fn remove(config: &Config, model: ModelName) -> Result<()> {
    let message = match connect_if_running(config).await? {
        Some(stream) => exchange(config, stream, Request::Remove { model }).await?,
        None => {
            // An absent socket alone doesn't exclude a starting or stopping server.
            let _lock = controller::try_lock(config)?
                .context("Cook is starting or stopping. Retry removal in a moment")?;
            History::load(&config.home)?.remove(&model, None, [])?
        }
    };
    crate::notice(&message);
    Ok(())
}

pub(crate) async fn list(config: &Config, json: bool) -> Result<()> {
    let bytes = match connect_if_running(config).await? {
        Some(stream) => {
            ensure!(
                stream.peer_cred()?.uid() == unsafe { libc::geteuid() },
                "Cook controller belongs to another user"
            );
            drop(stream);
            reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(Duration::from_secs(2))
                .timeout(Duration::from_secs(5))
                .build()?
                .get(format!("{}/models", config.endpoint()))
                .send()
                .await
                .context("Cannot fetch models from Cook")?
                .error_for_status()?
                .bytes()
                .await?
                .to_vec()
        }
        None => serde_json::to_vec(&History::load(&config.home)?.details(None))?,
    };
    let output = if json {
        bytes
    } else {
        let models: Vec<TableModel> =
            serde_json::from_slice(&bytes).context("Invalid Cook model catalog")?;
        let width = terminal_width();
        let links =
            io::stdout().is_terminal() && env::var_os("TERM").is_none_or(|term| term != "dumb");
        let mut output = table(&models, width, links);
        if models.iter().any(|m| m.ready_at.is_some()) {
            let api = format!("API  {}/v1", config.endpoint());
            if width.is_none_or(|limit| api.width() <= limit) {
                output.push_str(&format!("\n{api}\n"));
            }
        }
        output.into_bytes()
    };
    io::stdout().lock().write_all(&output)?;
    Ok(())
}

fn terminal_width() -> Option<usize> {
    env::var("COLUMNS")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|&width| width > 0)
        .or_else(|| {
            terminal_size::terminal_size_of(io::stdout())
                .map(|(terminal_size::Width(width), _)| usize::from(width))
                .filter(|&width| width > 0)
        })
}

fn table(models: &[TableModel], terminal_width: Option<usize>, links: bool) -> String {
    if models.is_empty() {
        return "No local models. Run 'cook pull lfm3' to download one\n".into();
    }
    let now = history::now();
    const WEIGHTS: usize = 5;
    let header = [
        "NAME",
        "VERSION",
        "PARAMS",
        "SIZE",
        "QUANT",
        "WEIGHTS",
        "CONTEXT",
        "ENGINE",
        "STATUS",
        "UPTIME",
        "LAST USED",
    ]
    .map(String::from);
    let mut rows = vec![(header, None)];
    rows.extend(models.iter().map(|model| {
        let (provider, url) = model.weights().unzip();
        let row = [
            model.name.clone(),
            model
                .recipe_version
                .as_deref()
                .and_then(|version| version.strip_prefix("sha256:"))
                .filter(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
                .map(|hex| &hex[..SHORT_VERSION])
                .unwrap_or("-")
                .to_owned(),
            model.parameter_size.clone().unwrap_or_else(|| "-".into()),
            model.size_bytes.map(size).unwrap_or_else(|| "-".into()),
            model
                .quantization
                .as_ref()
                .and_then(|quantization| {
                    quantization
                        .bits
                        .map(|bits| format!("{bits}-bit"))
                        .or_else(|| quantization.method.clone())
                })
                .or_else(|| model.recipe_quantization.clone())
                .unwrap_or_else(|| "-".into()),
            provider.unwrap_or("-").into(),
            model
                .context_length
                .map(|value| value.to_string())
                .unwrap_or_else(|| "-".into()),
            model.engine.clone().unwrap_or_else(|| "-".into()),
            if model.running_version.is_some() && model.running_version != model.recipe_version {
                format!("{} (update pending)", model.status)
            } else {
                model.status.clone()
            },
            model
                .ready_at
                .map(|time| elapsed(now.saturating_sub(time)))
                .unwrap_or_else(|| "-".into()),
            model
                .last_used
                .map(|time| last_used(now.saturating_sub(time)))
                .unwrap_or_else(|| "never".into()),
        ]
        .map(|value| {
            value
                .chars()
                .filter(|c| !c.is_control())
                .collect::<String>()
        });
        (row, url)
    }));
    let mut widths: [usize; 11] = std::array::from_fn(|i| {
        rows.iter()
            .map(|(row, _)| row[i].width())
            .max()
            .unwrap_or(0)
    });
    let mut columns: Vec<usize> = (0..widths.len()).collect();
    if models.iter().all(|m| m.ready_at.is_none()) {
        columns.remove(9);
    }
    if let Some(limit) = terminal_width.filter(|&width| width > 0)
        && columns.iter().map(|&i| widths[i]).sum::<usize>() + (columns.len() - 1) * 2 > limit
    {
        // Names can grow into spare space. Other text columns stay compact so
        // an unusually long engine or quantization name cannot crowd them out.
        let natural_name = widths[0];
        widths[0] = natural_name.min(12);
        for width in &mut widths[1..] {
            *width = (*width).min(20);
        }
        // Keep name, parameters, size and status longest. At tiny widths only name remains.
        for optional in [WEIGHTS, 6, 4, 10, 7, 9, 1, 2, 3, 8] {
            let total = columns.iter().map(|&i| widths[i]).sum::<usize>() + (columns.len() - 1) * 2;
            if total <= limit {
                break;
            }
            columns.retain(|&i| i != optional);
        }
        let other_columns = columns
            .iter()
            .filter(|&&i| i != 0)
            .map(|&i| widths[i])
            .sum::<usize>()
            + (columns.len() - 1) * 2;
        widths[0] = natural_name.min(limit.saturating_sub(other_columns));
    }
    let mut output = String::new();
    for (row, url) in rows {
        for (position, &i) in columns.iter().enumerate() {
            let cell = truncate(&row[i], widths[i]);
            // Wrap only the provider in OSC 8 after measuring and truncating it.
            if links
                && i == WEIGHTS
                && let Some(url) = &url
            {
                output.push_str(&format!("\x1b]8;;{url}\x1b\\{cell}\x1b]8;;\x1b\\"));
            } else {
                output.push_str(&cell);
            }
            if position < columns.len() - 1 {
                output.extend(std::iter::repeat_n(' ', widths[i] - cell.width() + 2));
            }
        }
        output.push('\n');
    }
    output
}

fn truncate(value: &str, width: usize) -> String {
    if value.width() <= width {
        return value.into();
    }
    if width == 0 {
        return String::new();
    }
    let mut clipped = String::new();
    for character in value.chars() {
        clipped.push(character);
        if clipped.width() > width - 1 {
            clipped.pop();
            break;
        }
    }
    clipped.push('…');
    clipped
}

pub(crate) fn size(bytes: u64) -> String {
    let units = ["B", "KB", "MB", "GB", "TB", "PB", "EB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1000.0 && unit < units.len() - 1 {
        value /= 1000.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", units[unit])
    }
}

fn elapsed(seconds: u64) -> String {
    match seconds {
        0..60 => format!("{seconds}s"),
        60..3600 => format!("{}m", seconds / 60),
        3600..86400 => format!("{}h", seconds / 3600),
        _ => format!("{}d", seconds / 86400),
    }
}

fn last_used(seconds: u64) -> String {
    if seconds < 60 {
        "just now".into()
    } else {
        format!("{} ago", elapsed(seconds))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_column_uses_the_recipe_when_the_package_has_no_single_precision() {
        let model: TableModel = serde_json::from_value(serde_json::json!({
            "name": "small", "status": "stopped", "recipe_quantization": "Q2"
        }))
        .unwrap();
        assert!(table(&[model], None, false).contains("Q2"));
    }

    #[test]
    fn weights_column_links_only_the_provider_to_the_pinned_weights() {
        let revision = "a".repeat(40);
        let mut model: TableModel = serde_json::from_value(serde_json::json!({
            "name": "small", "status": "stopped", "source": "org/model",
            "revision": revision, "file": "model-Q8_0.gguf"
        }))
        .unwrap();
        let render = |model: &TableModel, links| table(std::slice::from_ref(model), None, links);
        let plain = render(&model, false);
        assert!(!plain.contains('\x1b'));
        assert_eq!(
            plain.find("WEIGHTS").unwrap(),
            plain.lines().nth(1).unwrap().find("huggingface").unwrap()
        );
        let linked = |path: &str| {
            let url = format!("https://huggingface.co/org/model/{path}");
            plain.replace(
                "huggingface",
                &format!("\x1b]8;;{url}\x1b\\huggingface\x1b]8;;\x1b\\"),
            )
        };
        assert_eq!(
            render(&model, true),
            linked(&format!("blob/{revision}/model-Q8_0.gguf"))
        );
        model.file = None;
        assert_eq!(render(&model, true), linked(&format!("tree/{revision}")));
        let full_width = plain.lines().map(UnicodeWidthStr::width).max().unwrap();
        let narrow = table(std::slice::from_ref(&model), Some(full_width - 1), true);
        assert!(!narrow.contains("WEIGHTS") && !narrow.contains('\x1b'));
        assert!(
            narrow.contains("CONTEXT") && narrow.contains("QUANT") && narrow.contains("LAST USED")
        );
        assert_eq!(
            table(std::slice::from_ref(&model), Some(2), true),
            "N…\ns…\n"
        );

        model.revision = None;
        let unknown = render(&model, true);
        assert!(!unknown.contains("huggingface") && !unknown.contains('\x1b'));
        model.revision = Some(revision);
        model.file = Some("../other.gguf".into());
        assert_eq!(render(&model, true), unknown);
        model.file = None;
        model.source = Some("org/model\x1b\\".into());
        assert_eq!(render(&model, true), unknown);
    }

    #[test]
    fn resized_tables_fit_display_columns_and_preserve_essential_info() {
        let models = [TableModel {
            name: "org/a-very-long-model-name-with-a-specific-quantization-and-runtime".into(),
            recipe_version: Some(format!("sha256:{}", "0123456789abcdef".repeat(4))),
            running_version: None,
            source: None,
            revision: None,
            file: None,
            parameter_size: Some("1.7B".into()),
            size_bytes: Some(991059565),
            recipe_quantization: None,
            quantization: Some(Quantization {
                bits: None,
                group_size: None,
                method: Some("量子化方式の長い名前を表示する".into()),
            }),
            context_length: Some(8192),
            engine: Some("engine-東京-native-accelerator".into()),
            status: "busy".into(),
            ready_at: Some(history::now()),
            last_used: None,
        }];
        for width in 1..=200 {
            let output = table(&models, Some(width), false);
            assert_eq!(output.lines().count(), 2);
            for line in output.lines() {
                assert!(line.width() <= width, "{width}: {line}");
                assert!(!line.ends_with(' '), "{width}: trailing padding");
            }
            if width >= 20 {
                assert!(output.lines().next().unwrap().contains("NAME"));
                assert!(output.lines().next().unwrap().contains("STATUS"));
                assert!(output.lines().nth(1).unwrap().contains("busy"));
            }
        }
        let compact = table(&models, Some(80), false);
        assert!(compact.contains("VERSION") && compact.contains("0123456789ab "));
        let full = table(&models, None, false);
        assert!(full.contains("PARAMS") && full.contains("1.7B"));
        let wide = full.lines().map(UnicodeWidthStr::width).max().unwrap();
        assert_eq!(table(&models, Some(wide), false), full);
        assert!(table(&models, Some(40), false).contains('…'));
    }
}
