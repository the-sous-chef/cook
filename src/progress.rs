use std::{
    io::{self, IsTerminal, Write},
    time::Duration,
};

use crate::{ModelName, models::size};

#[derive(Clone, Debug, Default)]
pub(crate) struct Transfer {
    pub filename: String,
    pub position: Option<(usize, usize)>,
    pub bytes: u64,
    pub resumed: u64,
    pub verifying: bool,
    pub total: Option<u64>,
    pub elapsed: Duration,
}

impl Transfer {
    pub fn message(&self, model: &ModelName) -> String {
        let action = if self.verifying {
            "Verifying"
        } else {
            "Downloading"
        };
        let mut text = format!("{action} {model}  ");
        if let Some((number, count)) = self.position {
            let width = count.to_string().len();
            text.push_str(&format!("[{number:>width$}/{count}] "));
        }
        text.push_str(&self.filename);
        if self.bytes == 0 {
            return text;
        }
        let amount = |bytes| size(bytes).replace(".0 ", " ");
        text.push_str(&format!("  {}", amount(self.bytes)));
        if let Some(total) = self.total.filter(|&n| n > 0) {
            let percent = (self.bytes as f64 * 100.0 / total as f64).round() as u64;
            text.push_str(&format!(" / {}  {}%", amount(total), percent.min(100)));
        }
        if !self.elapsed.is_zero() {
            let rate = (self.bytes.saturating_sub(self.resumed) as f64 / self.elapsed.as_secs_f64())
                as u64;
            text.push_str(&format!("  {}/s", size(rate)));
        }
        text
    }
}

/// Erase transient status before printing any result, including on errors.
#[derive(Default)]
pub(crate) struct Line {
    visible: bool,
}

impl Line {
    pub fn enabled() -> bool {
        io::stderr().is_terminal()
            && io::stdout().is_terminal()
            && std::env::var_os("TERM").is_none_or(|term| term != "dumb")
    }

    pub fn show(&mut self, text: &str) {
        if !Self::enabled() {
            return;
        }
        let width = terminal_size::terminal_size_of(io::stderr())
            .filter(|(width, _)| width.0 > 0)
            .map_or(80, |(width, _)| usize::from(width.0))
            .saturating_sub(1);
        let compact;
        let text = if text.len() > width {
            // Preserve the counter's padding and the filename's starting column.
            let (prefix, rest) = text.split_at(text.find(']').map_or(0, |i| i + 1));
            compact = format!("{prefix}{}", rest.replace("  ", " ").replace(" / ", "/"));
            &compact
        } else {
            text
        };
        let text: String = text
            .chars()
            .filter(|c| !c.is_control())
            .take(width)
            .collect();
        let _ = write!(io::stderr().lock(), "\r\x1b[2K{text}");
        self.visible = true;
    }
}

impl Drop for Line {
    fn drop(&mut self) {
        if self.visible {
            let _ = write!(io::stderr().lock(), "\r\x1b[2K");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_counter_keeps_the_filename_aligned() {
        let model = ModelName::lfm3();
        let mut transfer = Transfer {
            filename: "config.json".into(),
            position: Some((9, 12)),
            ..Transfer::default()
        };
        assert_eq!(
            transfer.message(&model),
            "Downloading lfm3  [ 9/12] config.json"
        );
        transfer.position = Some((10, 12));
        assert_eq!(
            transfer.message(&model),
            "Downloading lfm3  [10/12] config.json"
        );
    }

    #[test]
    fn resumed_rate_counts_only_new_bytes() {
        let model = ModelName::lfm3();
        let mut transfer = Transfer {
            filename: "model.safetensors".into(),
            bytes: 700_000_000,
            resumed: 600_000_000,
            total: Some(1_000_000_000),
            elapsed: Duration::from_secs(10),
            ..Transfer::default()
        };
        assert_eq!(
            transfer.message(&model),
            "Downloading lfm3  model.safetensors  700 MB / 1 GB  70%  10.0 MB/s"
        );
        transfer.verifying = true;
        transfer.elapsed = Duration::ZERO;
        assert_eq!(
            transfer.message(&model),
            "Verifying lfm3  model.safetensors  700 MB / 1 GB  70%"
        );
    }

    #[test]
    fn transfer_does_not_guess_missing_lengths() {
        let model = ModelName::lfm3();
        let mut transfer = Transfer {
            filename: "model-00002-of-00004.safetensors".into(),
            position: Some((10, 12)),
            bytes: 624_000_000,
            total: Some(991_000_000),
            elapsed: Duration::from_secs(32),
            ..Transfer::default()
        };
        assert_eq!(
            transfer.message(&model),
            "Downloading lfm3  [10/12] model-00002-of-00004.safetensors  624 MB / 991 MB  63%  19.5 MB/s"
        );
        transfer.total = None;
        assert_eq!(
            transfer.message(&model),
            "Downloading lfm3  [10/12] model-00002-of-00004.safetensors  624 MB  19.5 MB/s"
        );
        transfer.position = None;
        assert_eq!(
            transfer.message(&model),
            "Downloading lfm3  model-00002-of-00004.safetensors  624 MB  19.5 MB/s"
        );
    }
}
