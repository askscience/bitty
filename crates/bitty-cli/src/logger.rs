use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_LOG_BYTES: u64 = 1_048_576;
const ROTATED_LOGS: usize = 3;

/// The data directory given on the command line, when there is one.
static DATA_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// A command with `--data-dir` logs there, not in the log of the installed node.
pub fn use_data_dir(data_dir: PathBuf) {
    let _ = DATA_DIR.set(data_dir);
}

pub fn log_default(message: impl AsRef<str>) {
    let data_dir = DATA_DIR.get().cloned().unwrap_or_else(default_data_dir);
    let _ = log(&data_dir, message);
}

pub fn log(data_dir: &Path, message: impl AsRef<str>) -> std::io::Result<()> {
    let log_dir = data_dir.join("logs");
    std::fs::create_dir_all(&log_dir)?;
    let path = log_dir.join("bitty.log");
    rotate_if_needed(&path)?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(file, "{} {}", timestamp(), message.as_ref())
}

pub fn log_path(data_dir: &Path) -> PathBuf {
    data_dir.join("logs").join("bitty.log")
}

pub fn rotate_if_needed(path: &Path) -> std::io::Result<()> {
    let Ok(metadata) = std::fs::metadata(path) else {
        return Ok(());
    };
    if metadata.len() < MAX_LOG_BYTES {
        return Ok(());
    }
    for index in (1..=ROTATED_LOGS).rev() {
        let from = if index == 1 {
            path.to_path_buf()
        } else {
            rotated_path(path, index - 1)
        };
        let to = rotated_path(path, index);
        if from.exists() {
            let _ = std::fs::remove_file(&to);
            let _ = std::fs::rename(from, to);
        }
    }
    Ok(())
}

pub fn read_last_lines(path: &Path, count: usize) -> std::io::Result<String> {
    let contents = std::fs::read_to_string(path)?;
    let lines = contents.lines().collect::<Vec<_>>();
    let start = lines.len().saturating_sub(count);
    Ok(lines[start..].join("\n"))
}

fn rotated_path(path: &Path, index: usize) -> PathBuf {
    PathBuf::from(format!("{}.{}", path.display(), index))
}

fn timestamp() -> String {
    format!("[{}]", utc_time())
}

/// The time now in UTC, as `2026-12-11 06:50:01`: the same on every node of a network,
/// whatever the zone of the machine.
pub fn utc_time() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or_default();
    utc_time_of(seconds)
}

fn utc_time_of(seconds: u64) -> String {
    let days = (seconds / 86_400) as i64;
    let rest = seconds % 86_400;
    // days since 1970-01-01 to a civil date (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}",
        rest / 3_600,
        rest % 3_600 / 60,
        rest % 60
    )
}

/// A line of a log without the time in front of it.
pub fn without_time(line: &str) -> &str {
    match line
        .strip_prefix('[')
        .and_then(|rest| rest.split_once("] "))
    {
        Some((time, rest))
            if time
                .chars()
                .all(|c| c.is_ascii_digit() || " -:".contains(c)) =>
        {
            rest
        }
        _ => line,
    }
}

/// What the node prints, written to its log with the time in front of every line. The
/// background node writes into this through a pipe: the log then also rotates, where a
/// file given to the node directly would keep growing under its old name.
pub fn copy_lines_into_log(data_dir: &Path) -> std::io::Result<()> {
    use std::io::BufRead;
    let path = log_path(data_dir);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let open = |path: &Path| {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
    };
    let mut file = open(&path)?;
    let mut written = std::fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let mut line = Vec::new();
    loop {
        line.clear();
        if input.read_until(b'\n', &mut line)? == 0 {
            return Ok(());
        }
        let text = String::from_utf8_lossy(&line);
        let text = text.trim_end_matches(['\r', '\n']);
        if written >= MAX_LOG_BYTES {
            drop(file);
            rotate_if_needed(&path)?;
            file = open(&path)?;
            written = std::fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
        }
        let stamped = format!("{} {text}\n", timestamp());
        written += stamped.len() as u64;
        // a full disk must not stop the node: the line is lost, the next one is tried
        let _ = file.write_all(stamped.as_bytes());
    }
}

fn default_data_dir() -> PathBuf {
    std::env::var("BITTY_DATA_DIR")
        .ok()
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .or_else(|_| std::env::var("USERPROFILE"))
                .ok()
                .map(|home| PathBuf::from(home).join(".bitty"))
        })
        .unwrap_or_else(|| PathBuf::from(".bitty"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_lines_returns_requested_tail() {
        let dir = std::env::temp_dir().join(format!("bitty-log-test-{}", timestamp()));
        let path = log_path(&dir);
        log(&dir, "one").unwrap();
        log(&dir, "two").unwrap();
        let tail = read_last_lines(&path, 1).unwrap();
        assert!(tail.contains("two"));
        assert!(!tail.contains("one"));
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
mod time_tests {
    use super::*;

    #[test]
    fn utc_time_is_a_calendar_date() {
        assert_eq!(utc_time_of(0), "1970-01-01 00:00:00");
        assert_eq!(utc_time_of(951_782_400), "2000-02-29 00:00:00");
        assert_eq!(utc_time_of(1_796_989_343), "2026-12-11 11:42:23");
    }

    #[test]
    fn the_time_is_taken_off_a_line() {
        assert_eq!(without_time("[2026-12-11 05:42:23] hello"), "hello");
        assert_eq!(without_time("[1796989343] hello"), "hello");
        assert_eq!(without_time("[node] hello"), "[node] hello");
        assert_eq!(without_time("hello"), "hello");
    }
}
