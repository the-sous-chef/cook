use std::{
    env,
    io::{self, Write},
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use unicode_width::UnicodeWidthStr;

use crate::{
    Config, ModelName, Request, connect_if_running, controller, exchange,
    history::{self, History, Quantization},
};

#[derive(Deserialize)]
struct TableModel {
    name: String,
    parameter_size: Option<String>,
    size_bytes: Option<u64>,
    quantization: Option<Quantization>,
    context_length: Option<u32>,
    engine: Option<String>,
    status: String,
    ready_at: Option<u64>,
    last_used: Option<u64>,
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
        let mut output = table(&models, width);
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

fn table(models: &[TableModel], terminal_width: Option<usize>) -> String {
    if models.is_empty() {
        return "No local models. Run 'cook pull lfm3' to download one\n".into();
    }
    let now = history::now();
    let mut rows = vec![
        [
            "NAME",
            "PARAMS",
            "SIZE",
            "QUANT",
            "CONTEXT",
            "ENGINE",
            "STATUS",
            "UPTIME",
            "LAST USED",
        ]
        .map(String::from),
    ];
    rows.extend(models.iter().map(|model| {
        [
            model.name.clone(),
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
                .unwrap_or_else(|| "-".into()),
            model
                .context_length
                .map(|value| value.to_string())
                .unwrap_or_else(|| "-".into()),
            model.engine.clone().unwrap_or_else(|| "-".into()),
            model.status.clone(),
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
        })
    }));
    let mut widths: [usize; 9] =
        std::array::from_fn(|i| rows.iter().map(|row| row[i].width()).max().unwrap_or(0));
    let mut columns: Vec<usize> = (0..widths.len()).collect();
    if models.iter().all(|m| m.ready_at.is_none()) {
        columns.remove(7);
    }
    if let Some(limit) = terminal_width.filter(|&width| width > 0)
        && columns.iter().map(|&i| widths[i]).sum::<usize>() + (columns.len() - 1) * 2 > limit
    {
        // Names can grow into spare space. Other text columns stay compact so
        // an unusually long engine or quantization name cannot crowd them out.
        widths[0] = widths[0].min(12);
        for width in &mut widths[1..] {
            *width = (*width).min(20);
        }
        // Keep name, parameters, size and status longest. At tiny widths only name remains.
        for optional in [4, 3, 8, 5, 7, 1, 2, 6] {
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
        let natural_name = rows.iter().map(|row| row[0].width()).max().unwrap_or(0);
        widths[0] = natural_name.min(limit.saturating_sub(other_columns));
    }
    let mut output = String::new();
    for row in rows {
        for (position, &i) in columns.iter().enumerate() {
            let cell = truncate(&row[i], widths[i]);
            output.push_str(&cell);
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
    fn resized_tables_fit_display_columns_and_preserve_essential_info() {
        let models = [TableModel {
            name: "org/a-very-long-model-name-with-a-specific-quantization-and-runtime".into(),
            parameter_size: Some("1.7B".into()),
            size_bytes: Some(991059565),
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
            let output = table(&models, Some(width));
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
        let full = table(&models, None);
        assert!(full.contains("PARAMS") && full.contains("1.7B"));
        let wide = full.lines().map(UnicodeWidthStr::width).max().unwrap();
        assert_eq!(table(&models, Some(wide)), full);
        assert!(table(&models, Some(40)).contains('…'));
    }
}
